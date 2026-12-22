/// A fixed-size history buffer. Allocated once; the oldest entry is overwritten.
#[derive(Clone, Debug)]
pub struct Ring {
    slots: Box<[f64]>,
    next: usize,
    len: usize,
}
impl Ring {
    /// # Panics
    /// If `capacity` is zero.
    pub fn new(capacity: usize) -> Self {
        assert!(
            capacity > 0,
            "a history buffer needs room for at least one value"
        );
        Ring {
            slots: vec![0.0; capacity].into(),
            next: 0,
            len: 0,
        }
    }

    /// Adds a value and returns the one it replaced, if the buffer was full.
    #[inline]
    pub fn push(&mut self, value: f64) -> Option<f64> {
        let old = std::mem::replace(&mut self.slots[self.next], value);
        self.next = if self.next + 1 == self.slots.len() {
            0
        } else {
            self.next + 1
        };
        if self.len == self.slots.len() {
            Some(old)
        } else {
            self.len += 1;
            None
        }
    }

    /// Entry `i`, counting from the oldest.
    #[inline]
    pub fn get(&self, i: usize) -> f64 {
        assert!(i < self.len, "entry {i} of {}", self.len);
        // `next` is where the oldest entry sits once the buffer is full.
        let start = if self.len == self.slots.len() {
            self.next
        } else {
            0
        };
        let at = start + i;
        self.slots[if at >= self.slots.len() {
            at - self.slots.len()
        } else {
            at
        }]
    }

    /// Oldest to newest.
    pub fn iter(&self) -> impl Iterator<Item = f64> + '_ {
        (0..self.len).map(|i| self.get(i))
    }

    pub fn clear(&mut self) {
        self.next = 0;
        self.len = 0;
    }

    /// True just after a push wrapped around to the first slot.
    #[inline]
    pub fn at_start(&self) -> bool {
        self.next == 0
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len == self.slots.len()
    }
}
