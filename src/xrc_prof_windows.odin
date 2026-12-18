#+build windows
package xrc

// XRC_PROF=1: a sampling profiler of xrc itself (its own iteration time: what a whole translation spends where). A
// thread stops each registered thread every millisecond, reads its instruction pointer and lets it go; at the end the
// samples by function (dbghelp, from xrc.pdb next to xrc.exe), the top XRC_PROF_TOP (default 40) on stderr: self time
// (where the code was), inclusive time (on the stack: RtlVirtualUnwind, up to PROF_DEPTH frames) and the callers of the
// top self-time functions. Registered: the main thread and x_par_run's workers.

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:sync"
import "core:thread"
import win32 "core:sys/windows"

x_prof_on: bool
@(private = "file") prof_mu: sync.Mutex
@(private = "file") prof_threads: [dynamic]win32.HANDLE
@(private = "file") prof_hist: map[u64]int
@(private = "file") prof_stop: bool
@(private = "file") prof_thread: ^thread.Thread
@(private = "file") prof_n: int

@(private = "file")
Ctx16 :: struct #align (16) {c: win32.CONTEXT}
@(private = "file") PROF_DEPTH :: 24
@(private = "file") prof_stacks: [dynamic][PROF_DEPTH]u64

@(private = "file")
Runtime_Function :: struct {begin, end, unwind: u32}
foreign import kernel32 "system:Kernel32.lib"
@(default_calling_convention = "system", private = "file")
foreign kernel32 {
	RtlLookupFunctionEntry :: proc(pc: u64, base: ^u64, history: rawptr) -> ^Runtime_Function ---
	RtlVirtualUnwind :: proc(kind: u32, base: u64, pc: u64, fe: ^Runtime_Function, ctx: ^win32.CONTEXT, handler_data: ^rawptr, establisher: ^u64, ctx_ptrs: rawptr) -> rawptr ---
}

// the calling thread to the sampled ones (until x_prof_leave); returns its handle (0: off)
x_prof_enter :: proc() -> win32.HANDLE {
	if !x_prof_on {return nil}
	h: win32.HANDLE
	p := win32.GetCurrentProcess()
	if !win32.DuplicateHandle(p, win32.GetCurrentThread(), p, &h, 0, false, win32.DUPLICATE_SAME_ACCESS) {return nil}
	sync.mutex_lock(&prof_mu)
	append(&prof_threads, h)
	sync.mutex_unlock(&prof_mu)
	return h
}

x_prof_leave :: proc(h: win32.HANDLE) {
	if h == nil {return}
	sync.mutex_lock(&prof_mu)
	for t, k in prof_threads {if t == h {unordered_remove(&prof_threads, k); break}}
	sync.mutex_unlock(&prof_mu)
	win32.CloseHandle(h)
}

x_prof_start :: proc() {
	if os.get_env("XRC_PROF", context.temp_allocator) == "" {return}
	x_prof_on = true
	win32.timeBeginPeriod(1)
	prof_hist = make(map[u64]int, 1 << 16)
	x_prof_enter()
	prof_thread = thread.create_and_start(proc() {
		c: Ctx16
		for !sync.atomic_load(&prof_stop) {
			sync.mutex_lock(&prof_mu)
			for h in prof_threads {
				if win32.SuspendThread(h) == ~win32.DWORD(0) {continue}
				c.c.ContextFlags = 0x0010000b // (CONTEXT_AMD64 | CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT)
				got := win32.GetThreadContext(h, &c.c)
				st: [PROF_DEPTH]u64
				if got {
					// (its stack, walked while it is stopped: RtlLookupFunctionEntry / RtlVirtualUnwind take no lock xrc
					// holds -- no module is loaded while it translates)
					st[0] = c.c.Rip
					for d in 1 ..< PROF_DEPTH {
						base: u64
						fe := RtlLookupFunctionEntry(c.c.Rip, &base, nil)
						if fe == nil {
							// (a leaf without unwind data: its return address on top of the stack -- only where it
							// stopped, not further up)
							if d != 1 || c.c.Rsp == 0 {break}
							c.c.Rip = (cast(^u64)uintptr(c.c.Rsp))^
							c.c.Rsp += 8
							st[d] = c.c.Rip
							continue
						}
						hd: rawptr
						est: u64
						RtlVirtualUnwind(0, base, c.c.Rip, fe, &c.c, &hd, &est, nil)
						if c.c.Rip == 0 {break}
						st[d] = c.c.Rip
					}
				}
				win32.ResumeThread(h)
				// (counted once it runs again: the map may allocate, and the stopped thread may hold the heap's lock)
				if got {prof_hist[st[0]] += 1; prof_n += 1; append(&prof_stacks, st)}
			}
			sync.mutex_unlock(&prof_mu)
			win32.Sleep(1)
		}
	})
}

x_prof_report :: proc() {
	if !x_prof_on {return}
	sync.atomic_store(&prof_stop, true)
	thread.join(prof_thread)
	proc_h := win32.GetCurrentProcess()
	win32.SymSetOptions(win32.SYMOPT_DEFERRED_LOADS | 0x2) // (SYMOPT_UNDNAME)
	win32.SymInitialize(proc_h, nil, true)
	names := make(map[u64]string)
	buf := make([]u8, size_of(win32.SYMBOL_INFO) + 512)
	name_of := proc(names: ^map[u64]string, buf: []u8, proc_h: win32.HANDLE, ip: u64) -> string {
		if n, ok := names[ip]; ok {return n}
		si := cast(^win32.SYMBOL_INFO)raw_data(buf)
		si.SizeOfStruct = size_of(win32.SYMBOL_INFO)
		si.MaxNameLen = 500
		disp: win32.DWORD64
		name := "?"
		if win32.SymFromAddr(proc_h, ip, &disp, si) {name = strings.clone(string(cstring(&si.Name[0])))}
		names[ip] = name
		return name
	}
	if dbg := os.get_env("XRC_PROF_STACKS", context.temp_allocator); dbg != "" {
		// (XRC_PROF_STACKS=NAME: a few whole stacks of the samples in NAME)
		shown := 0
		for &st in prof_stacks {
			if shown >= 8 {break}
			if name_of(&names, buf, proc_h, st[0]) != dbg {continue}
			shown += 1
			fmt.eprintf("xrc prof: stack:")
			for d in 0 ..< PROF_DEPTH {if st[d] == 0 {break}; fmt.eprintf(" %s", name_of(&names, buf, proc_h, st[d] - (d > 0 ? 1 : 0)))}
			fmt.eprintln()
		}
	}
	self := make(map[string]int)
	incl := make(map[string]int)
	callers := make(map[string]map[string]int)
	for &st in prof_stacks {
		f0 := name_of(&names, buf, proc_h, st[0])
		self[f0] += 1
		seen := make([dynamic]string, 0, PROF_DEPTH, context.temp_allocator)
		for d in 0 ..< PROF_DEPTH {
			if st[d] == 0 {break}
			nm := name_of(&names, buf, proc_h, st[d] - (d > 0 ? 1 : 0)) // (a return address: the call is the byte before)
			dup := false
			for x in seen {if x == nm {dup = true; break}}
			if !dup {append(&seen, nm); incl[nm] += 1}
		}
		// (the first caller that is not the function itself or a runtime / strings / fmt helper: who to blame)
		for d in 1 ..< PROF_DEPTH {
			if st[d] == 0 {break}
			nm := name_of(&names, buf, proc_h, st[d] - 1)
			if nm == f0 || !strings.has_prefix(nm, "xrc::") {continue}
			if !(f0 in callers) {callers[f0] = make(map[string]int)}
			m := &callers[f0]
			m[nm] += 1
			break
		}
		free_all(context.temp_allocator)
	}
	Kv :: struct {k: string, v: int}
	sorted :: proc(m: map[string]int) -> []Kv {
		kv := make([dynamic]Kv)
		for k, v in m {append(&kv, Kv{k, v})}
		slice.sort_by(kv[:], proc(x, y: Kv) -> bool {return x.v > y.v})
		return kv[:]
	}
	top := 40
	if v := os.get_env("XRC_PROF_TOP", context.temp_allocator); v != "" {if t, ok := strconv.parse_int(v); ok {top = t}}
	pct :: proc(v: int) -> f64 {return 100.0 * f64(v) / f64(max(prof_n, 1))}
	fmt.eprintf("xrc prof: %d samples (every registered thread, ~1 ms apart)\n", prof_n)
	fmt.eprintln("xrc prof: self time (first xrc:: caller of each)")
	for e, i in sorted(self) {
		if i >= top {break}
		by := ""
		if m, ok := callers[e.k]; ok {
			cs := sorted(m)
			for c, q in cs {if q >= 3 {break}; by = fmt.tprintf("%s %s %.0f%%", by, c.k, 100.0 * f64(c.v) / f64(e.v))}
		}
		fmt.eprintf("xrc prof: %6.2f%% %7d  %s  <-%s\n", pct(e.v), e.v, e.k, by)
	}
	fmt.eprintln("xrc prof: inclusive time")
	for e, i in sorted(incl) {
		if i >= top {break}
		fmt.eprintf("xrc prof: %6.2f%% %7d  %s\n", pct(e.v), e.v, e.k)
	}
}
