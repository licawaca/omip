use std::path::Path;

pub fn pack_screen_points_lparam(x: i32, y: i32) -> isize {
    let lx = (x as i16) as u16 as u32;
    let ly = (y as i16) as u16 as u32;
    ((ly << 16) | lx) as isize
}

#[cfg(windows)]
mod imp {
    use super::Path;
    use std::ffi::OsStr;
    use std::iter::once;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::{null, null_mut};

    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE, HWND, INVALID_HANDLE_VALUE,
        LPARAM, POINT, WPARAM,
    };
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Registry::{
        RegCloseKey, RegOpenKeyExW, RegQueryValueExW, HKEY, HKEY_CURRENT_USER,
        HKEY_LOCAL_MACHINE, KEY_READ,
    };
    use windows_sys::Win32::System::Threading::{
        CreateMutexW, GetExitCodeProcess, OpenMutexW, OpenProcess, ReleaseMutex,
        PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SET_QUOTA, PROCESS_TERMINATE,
    };
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, ReleaseCapture, VK_LBUTTON, VK_RBUTTON,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetCursorPos, GetSystemMetrics, MessageBoxW, PostMessageW, HTCAPTION, MB_ICONERROR,
        MB_ICONWARNING, MB_OK, SM_SWAPBUTTON, WM_NCLBUTTONDOWN,
    };

    const STILL_ACTIVE_CODE: u32 = 259;
    const SYNCHRONIZE_ACCESS: u32 = 0x0010_0000;

    fn to_wide(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(once(0)).collect()
    }

    pub struct MutexGuardHandle {
        handle: HANDLE,
    }

    unsafe impl Send for MutexGuardHandle {}
    unsafe impl Sync for MutexGuardHandle {}

    impl MutexGuardHandle {
        pub fn acquire(name: &str) -> Result<(Self, bool), String> {
            let wide = to_wide(name);
            let h = unsafe { CreateMutexW(null(), 0, wide.as_ptr()) };
            if h.is_null() || h == INVALID_HANDLE_VALUE {
                return Err(format!("CreateMutexW({name}) 失败: {}", unsafe { GetLastError() }));
            }
            let already = unsafe { GetLastError() } == ERROR_ALREADY_EXISTS;
            Ok((Self { handle: h }, already))
        }

        pub fn release_and_close(mut self) {
            if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
                unsafe {
                    ReleaseMutex(self.handle);
                    CloseHandle(self.handle);
                }
                self.handle = null_mut();
            }
        }
    }

    impl Drop for MutexGuardHandle {
        fn drop(&mut self) {
            if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
                unsafe {
                    ReleaseMutex(self.handle);
                    CloseHandle(self.handle);
                }
                self.handle = null_mut();
            }
        }
    }

    pub struct JobHandle {
        handle: HANDLE,
    }

    unsafe impl Send for JobHandle {}
    unsafe impl Sync for JobHandle {}

    impl JobHandle {
        pub fn new_kill_on_close() -> Result<Self, String> {
            let h = unsafe { CreateJobObjectW(null(), null()) };
            if h.is_null() || h == INVALID_HANDLE_VALUE {
                return Err(format!("CreateJobObjectW 失败: {}", unsafe { GetLastError() }));
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = unsafe {
                SetInformationJobObject(
                    h,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const std::ffi::c_void,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
            };
            if ok == 0 {
                let err = unsafe { GetLastError() };
                unsafe { CloseHandle(h) };
                return Err(format!("SetInformationJobObject 失败: {err}"));
            }
            Ok(Self { handle: h })
        }

        pub fn assign_pid(&self, pid: u32) -> Result<(), String> {
            let proc_h = unsafe { OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid) };
            if proc_h.is_null() {
                return Err(format!("OpenProcess({pid}) 失败: {}", unsafe { GetLastError() }));
            }
            let ok = unsafe { AssignProcessToJobObject(self.handle, proc_h) };
            let err = unsafe { GetLastError() };
            unsafe { CloseHandle(proc_h) };
            if ok == 0 {
                return Err(format!("AssignProcessToJobObject({pid}) 失败: {err}"));
            }
            Ok(())
        }

        pub fn terminate(&self) {
            if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
                unsafe {
                    TerminateJobObject(self.handle, 1);
                }
            }
        }
    }

    impl Drop for JobHandle {
        fn drop(&mut self) {
            if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
                unsafe {
                    TerminateJobObject(self.handle, 1);
                    CloseHandle(self.handle);
                }
                self.handle = null_mut();
            }
        }
    }

    pub fn is_named_mutex_held(name: &str) -> bool {
        let wide = to_wide(name);
        let h = unsafe { OpenMutexW(SYNCHRONIZE_ACCESS, 0, wide.as_ptr()) };
        if h.is_null() {
            return false;
        }
        unsafe { CloseHandle(h) };
        true
    }

    pub fn is_pid_alive(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if h.is_null() {
            return false;
        }
        let mut exit_code: u32 = 0;
        let ok = unsafe { GetExitCodeProcess(h, &mut exit_code) };
        unsafe { CloseHandle(h) };
        ok != 0 && exit_code == STILL_ACTIVE_CODE
    }

    pub fn is_setup_locked(app_root: &Path) -> bool {
        if is_named_mutex_held("Global\\MIDI AI Studio Setup Lock") {
            return true;
        }
        let lock_file = app_root.join("bootstrap").join("install.lock");
        if let Ok(content) = std::fs::read_to_string(&lock_file) {
            for line in content.lines() {
                if let Some(rest) = line.trim().strip_prefix("pid=") {
                    if let Ok(pid) = rest.trim().parse::<u32>() {
                        if is_pid_alive(pid) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    fn read_reg_pv(root: HKEY, subkey: &str) -> Option<String> {
        let wide_sub = to_wide(subkey);
        let mut hkey: HKEY = null_mut();
        let rc = unsafe { RegOpenKeyExW(root, wide_sub.as_ptr(), 0, KEY_READ, &mut hkey) };
        if rc != 0 {
            return None;
        }
        let val_name = to_wide("pv");
        let mut buf = vec![0u16; 256];
        let mut cb = (buf.len() * 2) as u32;
        let rc2 = unsafe {
            RegQueryValueExW(
                hkey,
                val_name.as_ptr(),
                null_mut(),
                null_mut(),
                buf.as_mut_ptr() as *mut u8,
                &mut cb,
            )
        };
        unsafe { RegCloseKey(hkey) };
        if rc2 != 0 || cb < 2 {
            return None;
        }
        let len = (cb as usize) / 2;
        let s = String::from_utf16_lossy(&buf[..len])
            .trim_end_matches('\0')
            .to_string();
        if s.is_empty() || s == "0.0.0.0" {
            None
        } else {
            Some(s)
        }
    }

    pub fn check_webview2_installed() -> bool {
        let keys = [
            (
                HKEY_LOCAL_MACHINE,
                "SOFTWARE\\WOW6432Node\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",
            ),
            (
                HKEY_LOCAL_MACHINE,
                "SOFTWARE\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",
            ),
            (
                HKEY_CURRENT_USER,
                "Software\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",
            ),
        ];
        keys.iter().any(|(root, sub)| read_reg_pv(*root, sub).is_some())
    }

    pub fn show_message_box(title: &str, text: &str, is_error: bool) {
        let wt = to_wide(title);
        let wx = to_wide(text);
        let flags = MB_OK | if is_error { MB_ICONERROR } else { MB_ICONWARNING };
        unsafe {
            MessageBoxW(null_mut(), wx.as_ptr(), wt.as_ptr(), flags);
        }
    }

    pub fn begin_native_window_drag(hwnd_raw: usize) {
        if hwnd_raw == 0 {
            return;
        }
        unsafe {
            let primary_vkey = if GetSystemMetrics(SM_SWAPBUTTON) != 0 {
                VK_RBUTTON
            } else {
                VK_LBUTTON
            };
            if (GetAsyncKeyState(primary_vkey as i32) as u16 & 0x8000) == 0 {
                return;
            }
            let mut pt = POINT { x: 0, y: 0 };
            let _ = GetCursorPos(&mut pt);
            let lparam = super::pack_screen_points_lparam(pt.x, pt.y) as LPARAM;
            let _ = ReleaseCapture();
            let _ = PostMessageW(
                hwnd_raw as HWND,
                WM_NCLBUTTONDOWN,
                HTCAPTION as WPARAM,
                lparam,
            );
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::Path;

    pub struct MutexGuardHandle;
    impl MutexGuardHandle {
        pub fn acquire(_name: &str) -> Result<(Self, bool), String> {
            Ok((Self, false))
        }
        pub fn release_and_close(self) {}
    }

    pub struct JobHandle;
    impl JobHandle {
        pub fn new_kill_on_close() -> Result<Self, String> {
            Ok(Self)
        }
        pub fn assign_pid(&self, _pid: u32) -> Result<(), String> {
            Ok(())
        }
        pub fn terminate(&self) {}
    }

    pub fn is_setup_locked(_app_root: &Path) -> bool {
        false
    }
    pub fn check_webview2_installed() -> bool {
        true
    }
    pub fn show_message_box(_title: &str, _text: &str, _is_error: bool) {}
    pub fn begin_native_window_drag(_hwnd_raw: usize) {}
}

pub use imp::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_job_object_and_mutex_acquire_release() {
        let unique = format!("Local\\omip_test_mutex_{}", std::process::id());
        let (guard, already) = MutexGuardHandle::acquire(&unique).expect("acquire mutex");
        assert!(!already);
        guard.release_and_close();

        let job = JobHandle::new_kill_on_close().expect("create job object");
        job.terminate();
    }

    #[test]
    fn test_webview2_detection_runs_cleanly() {
        // 本机已安装 WebView2，验证注册表查询路径有效
        let installed = check_webview2_installed();
        assert!(installed, "expected Microsoft Edge WebView2 Runtime to be installed");
    }

    #[test]
    fn test_pack_screen_points_lparam() {
        for &(x, y) in &[(0, 0), (640, 360), (-500, 20), (1920, -120)] {
            let lparam = pack_screen_points_lparam(x, y) as u32;
            let unpacked_x = (lparam & 0xFFFF) as u16 as i16 as i32;
            let unpacked_y = ((lparam >> 16) & 0xFFFF) as u16 as i16 as i32;
            assert_eq!(unpacked_x, x);
            assert_eq!(unpacked_y, y);
        }
    }
}

