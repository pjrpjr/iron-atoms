//! Shared bounded scratch arena cursor & slice helpers (#![no_std], zero heap).

pub struct ScratchCursor<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> ScratchCursor<'a> {
    #[inline]
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    #[inline]
    pub fn checkpoint(&self) -> usize {
        self.pos
    }

    #[inline]
    pub fn restore(&mut self, mark: usize) {
        if mark <= self.pos {
            self.pos = mark;
        }
    }

    #[inline]
    fn alloc_bytes(&mut self, bytes: usize, align: usize) -> Option<usize> {
        let mask = align.checked_sub(1)?;
        let base_addr = self.buf.as_ptr() as usize;
        let cur_addr = base_addr.checked_add(self.pos)?;
        let aligned_addr = cur_addr.checked_add(mask)? & !mask;
        let aligned_off = aligned_addr.checked_sub(base_addr)?;
        let end = aligned_off.checked_add(bytes)?;
        if end > self.buf.len() {
            return None;
        }
        self.pos = end;
        Some(aligned_off)
    }

    pub fn alloc_f64(&mut self, len: usize) -> Option<&'a mut [f64]> {
        let bytes = len.checked_mul(8)?;
        let off = self.alloc_bytes(bytes, 8)?;
        let ptr = unsafe { self.buf.as_mut_ptr().add(off) as *mut f64 };
        let s = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
        s.fill(0.0);
        Some(s)
    }

    pub fn alloc_i64(&mut self, len: usize) -> Option<&'a mut [i64]> {
        let bytes = len.checked_mul(8)?;
        let off = self.alloc_bytes(bytes, 8)?;
        let ptr = unsafe { self.buf.as_mut_ptr().add(off) as *mut i64 };
        let s = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
        s.fill(0);
        Some(s)
    }

    pub fn alloc_u64(&mut self, len: usize) -> Option<&'a mut [u64]> {
        let bytes = len.checked_mul(8)?;
        let off = self.alloc_bytes(bytes, 8)?;
        let ptr = unsafe { self.buf.as_mut_ptr().add(off) as *mut u64 };
        let s = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
        s.fill(0);
        Some(s)
    }

    pub fn alloc_i32(&mut self, len: usize) -> Option<&'a mut [i32]> {
        let bytes = len.checked_mul(4)?;
        let off = self.alloc_bytes(bytes, 4)?;
        let ptr = unsafe { self.buf.as_mut_ptr().add(off) as *mut i32 };
        let s = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
        s.fill(0);
        Some(s)
    }

    pub fn alloc_u32(&mut self, len: usize) -> Option<&'a mut [u32]> {
        let bytes = len.checked_mul(4)?;
        let off = self.alloc_bytes(bytes, 4)?;
        let ptr = unsafe { self.buf.as_mut_ptr().add(off) as *mut u32 };
        let s = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
        s.fill(0);
        Some(s)
    }

    pub fn alloc_u16(&mut self, len: usize) -> Option<&'a mut [u16]> {
        let bytes = len.checked_mul(2)?;
        let off = self.alloc_bytes(bytes, 2)?;
        let ptr = unsafe { self.buf.as_mut_ptr().add(off) as *mut u16 };
        let s = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
        s.fill(0);
        Some(s)
    }

    pub fn alloc_u8(&mut self, len: usize) -> Option<&'a mut [u8]> {
        let off = self.alloc_bytes(len, 1)?;
        let ptr = unsafe { self.buf.as_mut_ptr().add(off) };
        let s = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
        s.fill(0);
        Some(s)
    }
}
