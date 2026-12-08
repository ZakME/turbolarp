//! Single-query coverage index, adapted from the CNF-Larp journal (72dadfb).
//! Keep the original observations for diagnostic attribution and small journals.

const INDEX_AT: usize = 32;

/// Same lifetime as the journal's original list. Never union adjacent
/// observations: a hit needs one successful query containing both ends.
/// The non-dominated intervals have strictly increasing starts AND ends.
/// Thus the last start <= first has the largest eligible end.
pub(super) struct Ahead {
    pub(super) raw: Vec<(usize, usize)>,
    index: Vec<(usize, usize)>,
}
impl Ahead {
    pub(super) const fn new() -> Self {
        Self {
            raw: Vec::new(),
            index: Vec::new(),
        }
    }
    pub(super) fn clear(&mut self) {
        self.raw.clear();
        self.index.clear();
    }
    pub(super) fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }
    pub(super) fn push(&mut self, r: (usize, usize)) {
        self.raw.push(r);
        // Keep small journals linear.
        if self.raw.len() < INDEX_AT {
            return;
        }
        let from = if self.index.is_empty() {
            0
        } else {
            self.raw.len() - 1
        };
        for &(lo, hi) in &self.raw[from..] {
            let i = self.index.partition_point(|&(a, _)| a < lo);
            if i != 0 && self.index[i - 1].1 >= hi {
                continue;
            }
            if self.index.get(i).is_some_and(|&(a, b)| a == lo && b >= hi) {
                continue;
            }
            let n = self.index[i..].partition_point(|&(_, b)| b <= hi);
            if n == 0 {
                self.index.insert(i, (lo, hi));
            } else {
                self.index[i] = (lo, hi);
                self.index.drain(i + 1..i + n);
            }
        }
    }
    pub(super) fn contains(&self, first: usize, last: usize) -> bool {
        if self.index.is_empty() {
            return self.raw.iter().any(|&(a, b)| a <= first && last <= b);
        }
        let i = self.index.partition_point(|&(a, _)| a <= first);
        i != 0 && last <= self.index[i - 1].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coverage_is_single_range_even_when_nested_adjacent_or_reset() {
        let mut a = Ahead::new();
        let mut seed = 19u64;
        for _ in 0..40 {
            a.clear();
            assert!(!a.contains(0, 1));
            for i in 0..200 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let lo = (seed >> 32) as usize % 512;
                a.push((lo, lo + 1 + i % 32));
                for q in (0..560).step_by(7) {
                    let hi = q + i % 41;
                    assert_eq!(
                        a.contains(q, hi),
                        a.raw.iter().any(|&(l, h)| l <= q && hi <= h)
                    );
                }
            }
        }
        a.clear();
        for i in 0..100 {
            a.push((i, i + 1));
        }
        assert!(!a.contains(0, 2));
        assert!(a.contains(50, 51));
    }

    #[test]
    fn promotion_and_clear_preserve_exact_coverage() {
        let mut a = Ahead::new();
        for i in (1..INDEX_AT).rev() {
            a.push((2 * i, 2 * i + 1));
        }
        assert!(a.index.is_empty());
        a.push((2, 2 * INDEX_AT));
        assert!(!a.index.is_empty());
        assert!(a.contains(3, 2 * INDEX_AT));
        assert!(!a.contains(1, 2 * INDEX_AT));
        assert_eq!(a.raw.len(), INDEX_AT);
        a.clear();
        assert!(a.is_empty());
        assert!(!a.contains(3, 4));
    }
}
