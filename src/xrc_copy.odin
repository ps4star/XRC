package xrc

// ---- copy runs (x_copy_run) ----
// The game copies vectors and matrices as dword pairs, MSVC's way: `mov r, [s + k]; mov [d + k], r` for k = 0, 4, 8, 12
// (about 15,700 runs of four or more in FF13). Translated one by one, the C compiler cannot merge them: guest memory is
// one array, and each store may change what the next load reads (d and s may overlap). A run of n >= X_COPY_MIN such
// pairs (consecutive offsets, the same two base registers, no label inside, the loaded registers neither base) becomes
//   one copy of 4n bytes (XRC_COPYN: memcpy of a constant size, a vector load and store), when the destination does not
//   start inside the source's first 4n - 1 bytes after it -- the only overlap in which copying dword by dword forwards
//   differs from copying the whole block at once;
//   else xrc_copy_dw: the dwords one by one, as the original does (a shared helper, out of line);
// and then each loaded register its last value, read back from the destination (where it was stored; no later pair of
// the run writes there), so both ways leave the registers as the original does. The pairs touch no flags.
// XRC_NO_COPYRUN=1: off.

import "core:fmt"
import "core:os"
import x86 "core:rexcode/isa/x86"

X_COPY_MIN :: 3
X_COPY_MAX :: 16 // (pairs: 64 bytes)

x_copy_state := -1 // -1: not read yet; 0: off; 1: on
x_copy_on :: proc() -> bool {
	if x_copy_state < 0 {x_copy_state = os.get_env("XRC_NO_COPYRUN", context.temp_allocator) != "" ? 0 : 1}
	return x_copy_state == 1
}

// how many copy pairs start at ins[k] (0: not a run worth merging)
x_copy_run :: proc(xl: ^Xlat, ins: []Rx_Ins, k: int) -> int {
	if !x_copy_on() || ir_mode {return 0}
	simple :: proc(m: x86.Memory) -> bool {return m.segment == 0 && x86.mem_has_base(m) && !x86.mem_has_index(m)}
	n := 0
	sb, db: x86.Register
	so, d0: i32
	for j := k; j + 1 < len(ins) && n < X_COPY_MAX; j += 2 {
		ld, st := &ins[j], &ins[j + 1]
		if (j > k && ld.addr in xl.labels) || st.addr in xl.labels {break}
		if ld.inst.mnemonic != .MOV || st.inst.mnemonic != .MOV || ld.inst.operand_count != 2 || st.inst.operand_count != 2 {break}
		if ld.addr + ld.len != st.addr {break}
		l0, l1, s0, s1 := ld.inst.ops[0], ld.inst.ops[1], st.inst.ops[0], st.inst.ops[1]
		if l0.kind != .REGISTER || l1.kind != .MEMORY || s0.kind != .MEMORY || s1.kind != .REGISTER {break}
		if l1.size != 4 || s0.size != 4 || x86.reg_class(l0.reg) != x86.REG_GPR32 || s1.reg != l0.reg {break}
		if !simple(l1.mem) || !simple(s0.mem) {break}
		r := l0.reg
		if r == x86.ESP {break}
		if n == 0 {
			sb, so = x86.mem_base(l1.mem), l1.mem.disp
			db, d0 = x86.mem_base(s0.mem), s0.mem.disp
		} else if x86.mem_base(l1.mem) != sb || x86.mem_base(s0.mem) != db || l1.mem.disp != so + i32(4 * n) || s0.mem.disp != d0 + i32(4 * n) {
			break
		}
		if r == sb || r == db {break}
		n += 1
	}
	return n >= X_COPY_MIN ? n : 0
}

// the C for the run of n pairs at ins[k]
x_copy_emit :: proc(xl: ^Xlat, ins: []Rx_Ins, k, n: int) {
	s, _ := x_addr(ins[k].inst.ops[1].mem)
	d, _ := x_addr(ins[k + 1].inst.ops[0].mem)
	bytes := 4 * n
	pf(xl, "    /* %08x..%08x: %d dword copies, as one (x_copy_run) */", ins[k].addr, ins[k + 2 * n - 1].addr, n)
	pf(xl, "    { u32 _cs = (u32)(%s), _cd = (u32)(%s);", s, d)
	pf(xl, "      if (XRC_UNL((u32)(_cd - _cs - 1u) < %du)) xrc_copy_dw(_cd, _cs, %d); else XRC_COPYN(_cd, _cs, %d);", bytes - 1, n, bytes)
	// each register: from the last pair that loads it
	done: [16]bool
	for j := n - 1; j >= 0; j -= 1 {
		r := ins[k + 2 * j].inst.ops[0].reg
		hw := int(x86.reg_hw(r)) & 15
		if done[hw] {continue}
		done[hw] = true
		if x_copy_dead(ins, k + 2 * n, r) {continue}
		pf(xl, "      %s", x_reg_write(r, fmt.tprintf("M32(_cd + %du)", 4 * j)))
	}
	pf(xl, "    }")
}

// whether register r (32-bit) is dead after ins[from - 1]: on the straight path from ins[from] it is wholly written (mov,
// movzx, movsx, lea, pop into it) before anything reads any part of it. Conservative: a branch, a call, an instruction
// outside a short list (implicit register uses), or 12 instructions without an answer: live. (A label on the way does
// not matter: only this path's use of the value counts.)
x_copy_dead :: proc(ins: []Rx_Ins, from: int, r: x86.Register) -> bool {
	hw := int(x86.reg_hw(r))
	mentions :: proc(op: x86.Operand, hw: int) -> bool {
		#partial switch op.kind {
		case .REGISTER:
			cl := x86.reg_class(op.reg)
			h := int(x86.reg_hw(op.reg))
			if cl == x86.REG_GPR8H {h &= 3} else if cl != x86.REG_GPR32 && cl != x86.REG_GPR16 && cl != x86.REG_GPR8 {return false}
			return h == hw
		case .MEMORY:
			m := op.mem
			if x86.mem_has_base(m) && int(x86.reg_hw(x86.mem_base(m))) == hw {return true}
			if x86.mem_has_index(m) && int(x86.reg_hw(x86.mem_index(m))) == hw {return true}
		}
		return false
	}
	for j := from; j < len(ins) && j < from + 12; j += 1 {
		i := &ins[j]
		if i.addr != ins[j - 1].addr + ins[j - 1].len {return false} // (not the next instruction: another chunk)
		n := int(i.inst.operand_count)
		#partial switch i.inst.mnemonic {
		case .MOV, .MOVZX, .MOVSX, .LEA, .POP, .ADD, .SUB, .AND, .OR, .XOR, .CMP, .TEST, .PUSH, .INC, .DEC:
		case: return false
		}
		writes := false
		#partial switch i.inst.mnemonic {
		case .MOV, .MOVZX, .MOVSX, .LEA, .POP:
			writes = n >= 1 && i.inst.ops[0].kind == .REGISTER && x86.reg_class(i.inst.ops[0].reg) == x86.REG_GPR32 && int(x86.reg_hw(i.inst.ops[0].reg)) == hw
		}
		for q in 0 ..< n {
			if q == 0 && writes {continue}
			if mentions(i.inst.ops[q], hw) {return false}
		}
		if writes {return true}
	}
	return false
}
