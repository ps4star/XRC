#+build !windows
package xrc

// XRC_PROF (xrc_prof_windows.odin): Windows only
x_prof_on: bool
x_prof_enter :: proc() -> rawptr {return nil}
x_prof_leave :: proc(h: rawptr) {}
x_prof_start :: proc() {}
x_prof_report :: proc() {}
