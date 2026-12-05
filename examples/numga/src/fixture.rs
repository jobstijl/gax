//! The oracle's numbers for a port's tests: a text file written by a script of
//! `docs/research/experiments/` from numga itself, one line per quantity, `<key> <numbers…>`
//! (lines starting with `#` say where it came from). A port on a mesh that numga and gax number
//! the same way (`gax::mesh::Topology::grid` and the other constructors, `crate::shapes`)
//! compares with it entry by entry.

use std::collections::BTreeMap;

/// The quantities of one fixture file, by key.
pub struct Fixture(BTreeMap<String, Vec<f64>>);

impl Fixture {
    /// The fixture in `text` (a port reads its file with `include_str!`).
    ///
    /// # Panics
    /// If a line is not a key followed by numbers.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        let lines = text.lines().filter(|l| !l.starts_with('#'));
        let entries = lines.map(|l| {
            let mut words = l.split_ascii_whitespace();
            let key = words.next().expect("a key").to_owned();
            (key, words.map(|w| w.parse().expect("a number")).collect())
        });
        Fixture(entries.collect())
    }

    /// The numbers of `key`.
    ///
    /// # Panics
    /// If the fixture has no such key.
    #[must_use]
    pub fn numbers(&self, key: &str) -> &[f64] {
        let list = self.0.get(key);
        list.unwrap_or_else(|| panic!("the fixture has no `{key}`"))
    }

    /// The numbers of `key` in rows of `N`: the coefficients of a value at each site.
    ///
    /// # Panics
    /// If the fixture has no such key, or its count is not a multiple of `N`.
    pub fn rows<const N: usize>(&self, key: &str) -> impl ExactSizeIterator<Item = [f64; N]> + '_ {
        let numbers = self.numbers(key);
        assert!(numbers.len().is_multiple_of(N), "`{key}` in rows of {N}");
        numbers.as_chunks::<N>().0.iter().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::Fixture;

    #[test]
    fn a_fixture_reads_its_lines_by_key() {
        let fixture = Fixture::parse("# from the oracle\nareas 0.5 0.25\npoints 1 2 3 4 5 6\n");
        assert_eq!(fixture.numbers("areas"), [0.5, 0.25]);
        let rows: Vec<[f64; 3]> = fixture.rows("points").collect();
        assert_eq!(rows, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    }
}
