//! Image-pattern text: the natural sort order the runner lists images in,
//! and the globs the sniffer writes, each checked against the folder's full
//! listing before it is emitted.

use std::cmp::Ordering;
use std::collections::BTreeSet;

/// Natural (numeric-aware) string comparison: splits each string into runs
/// of ASCII digits and other characters, comparing digit runs by numeric
/// value, so `Im_2` sorts before `Im_10`. Equal strings under this order
/// fall back to plain byte order, so the order is total.
///
/// The manifest runner lists a glob's images in this order, which is the
/// order `by_index` pairs them in; the sniffer checks a `by_index` pairing
/// in the same order.
#[doc(hidden)]
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let mut ai = a.chars().peekable();
    let mut bi = b.chars().peekable();
    loop {
        match (ai.peek().copied(), bi.peek().copied()) {
            (None, None) => return a.cmp(b),
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(ca), Some(cb)) => {
                if ca.is_ascii_digit() && cb.is_ascii_digit() {
                    let na = take_digits(&mut ai);
                    let nb = take_digits(&mut bi);
                    // Compare by numeric value; fall back to string length
                    // then lexically for runs too long for u128.
                    let cmp = match (na.parse::<u128>(), nb.parse::<u128>()) {
                        (Ok(x), Ok(y)) => x.cmp(&y),
                        _ => na.len().cmp(&nb.len()).then_with(|| na.cmp(&nb)),
                    };
                    if cmp != Ordering::Equal {
                        return cmp;
                    }
                } else {
                    let cmp = ca.cmp(&cb);
                    if cmp != Ordering::Equal {
                        return cmp;
                    }
                    ai.next();
                    bi.next();
                }
            }
        }
    }
}

/// The end of the number `[+-]?[0-9]+(\.[0-9]+)?` that starts at
/// `chars[i]`, when one does. A `+` or `-` right after a digit separates
/// two numbers (`2025-01`) rather than signing the second.
pub(super) fn number_end(chars: &[char], i: usize) -> Option<usize> {
    let digits_from = |mut j: usize| {
        while j < chars.len() && chars[j].is_ascii_digit() {
            j += 1;
        }
        j
    };
    let mut start = i;
    if matches!(chars.get(i), Some('+' | '-')) {
        if i > 0 && chars[i - 1].is_ascii_digit() {
            return None;
        }
        start += 1;
    }
    let end = digits_from(start);
    if end == start {
        return None;
    }
    match (chars.get(end), chars.get(end + 1)) {
        (Some('.'), Some(c)) if c.is_ascii_digit() => Some(digits_from(end + 1)),
        _ => Some(end),
    }
}

/// A number's text by its value: no `+`, no leading zeros, no trailing
/// zeros of a fraction, no sign on zero (`-007.50` reads `-7.5`, `+0.0`
/// reads `0`, `00003` reads `3`). Two view numbers are the same view when
/// they read the same.
pub(super) fn by_value(text: &str) -> String {
    let (negative, rest) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let (int, frac) = rest.split_once('.').unwrap_or((rest, ""));
    let int = int.trim_start_matches('0');
    let int = if int.is_empty() { "0" } else { int };
    let frac = frac.trim_end_matches('0');
    let mut out = String::with_capacity(text.len());
    if negative && (int != "0" || !frac.is_empty()) {
        out.push('-');
    }
    out.push_str(int);
    if !frac.is_empty() {
        out.push('.');
        out.push_str(frac);
    }
    out
}

fn take_digits(it: &mut std::iter::Peekable<std::str::Chars<'_>>) -> String {
    let mut s = String::new();
    while let Some(&c) = it.peek() {
        if c.is_ascii_digit() {
            s.push(c);
            it.next();
        } else {
            break;
        }
    }
    s
}

/// One element of a glob path component.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    /// One literal character.
    Lit(char),
    /// `*`: any run of characters within the component.
    Star,
    /// `[...]`: one character of the set.
    Class(Vec<char>),
    /// `[0-9]`: one ASCII digit.
    Digit,
}

/// A glob as the runner's `glob` crate reads it: `/`-separated components,
/// `*` never crossing a separator.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct Glob {
    components: Vec<Vec<Tok>>,
}

impl Glob {
    pub(super) fn new() -> Self {
        Self {
            components: vec![Vec::new()],
        }
    }

    /// Append literal text; a `/` starts a new component.
    pub(super) fn lit(&mut self, text: &str) -> &mut Self {
        for c in text.chars() {
            if c == '/' {
                self.components.push(Vec::new());
            } else {
                self.last().push(Tok::Lit(c));
            }
        }
        self
    }

    /// Append `*`.
    pub(super) fn star(&mut self) -> &mut Self {
        self.last().push(Tok::Star);
        self
    }

    /// Append `[0-9]*`: a run of characters that starts with a digit.
    pub(super) fn digit_star(&mut self) -> &mut Self {
        self.last().push(Tok::Digit);
        self.last().push(Tok::Star);
        self
    }

    /// Append the extension of `raw_exts` (the on-disk spellings of one
    /// lower-case extension): verbatim when they agree, else one
    /// `[xX]` class per letter so a case-sensitive file system finds every
    /// spelling.
    pub(super) fn ext(&mut self, raw_exts: &BTreeSet<&str>) -> &mut Self {
        self.last().push(Tok::Lit('.'));
        match raw_exts.iter().next() {
            Some(only) if raw_exts.len() == 1 => {
                for c in only.chars() {
                    self.last().push(Tok::Lit(c));
                }
            }
            _ => {
                let lower = raw_exts
                    .iter()
                    .next()
                    .map(|e| e.to_ascii_lowercase())
                    .unwrap_or_default();
                for c in lower.chars() {
                    let up = c.to_ascii_uppercase();
                    let tok = if up == c {
                        Tok::Lit(c)
                    } else {
                        Tok::Class(vec![c, up])
                    };
                    self.last().push(tok);
                }
            }
        }
        self
    }

    fn last(&mut self) -> &mut Vec<Tok> {
        // `components` is never empty: `new` starts it with one.
        let n = self.components.len();
        &mut self.components[n - 1]
    }

    /// Whether `path` (relative, `/`-separated) matches.
    pub(super) fn matches(&self, path: &str) -> bool {
        let parts: Vec<&str> = path.split('/').collect();
        parts.len() == self.components.len()
            && parts.iter().zip(&self.components).all(|(part, toks)| {
                let chars: Vec<char> = part.chars().collect();
                match_component(toks, &chars)
            })
    }

    /// The glob text. Literal `*`, `?`, `[` and `]` are bracketed (`[*]`),
    /// as the `glob` crate escapes them.
    pub(super) fn render(&self) -> String {
        let mut out = String::new();
        for (i, toks) in self.components.iter().enumerate() {
            if i > 0 {
                out.push('/');
            }
            for tok in toks {
                match tok {
                    Tok::Lit(c @ ('*' | '?' | '[' | ']')) => {
                        out.push('[');
                        out.push(*c);
                        out.push(']');
                    }
                    Tok::Lit(c) => out.push(*c),
                    Tok::Star => out.push('*'),
                    Tok::Digit => out.push_str("[0-9]"),
                    Tok::Class(set) => {
                        out.push('[');
                        out.extend(set.iter());
                        out.push(']');
                    }
                }
            }
        }
        out
    }
}

fn match_component(toks: &[Tok], text: &[char]) -> bool {
    match toks.split_first() {
        None => text.is_empty(),
        Some((Tok::Star, rest)) => {
            (0..=text.len()).any(|skip| match_component(rest, &text[skip..]))
        }
        Some((tok, rest)) => match text.split_first() {
            None => false,
            Some((c, tail)) => {
                let ok = match tok {
                    Tok::Lit(l) => l == c,
                    Tok::Class(set) => set.contains(c),
                    Tok::Digit => c.is_ascii_digit(),
                    Tok::Star => unreachable!("handled above"),
                };
                ok && match_component(rest, tail)
            }
        },
    }
}

/// `text` with every regex metacharacter escaped (the `regex` crate's set).
pub(super) fn regex_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if r"\.+*?()|[]{}^$#&-~".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_order_compares_digit_runs_by_value() {
        let mut names = vec!["Im_10.png", "Im_2.png", "Im_1.png", "a/9/x", "a/10/x"];
        names.sort_by(|a, b| natural_cmp(a, b));
        assert_eq!(
            names,
            ["Im_1.png", "Im_2.png", "Im_10.png", "a/9/x", "a/10/x"]
        );
        assert_eq!(natural_cmp("01", "1"), "01".cmp("1"));
    }

    #[test]
    fn numbers_are_signed_decimals_read_by_value() {
        let chars: Vec<char> = "a-1.50_2025-01.x+3.".chars().collect();
        assert_eq!(number_end(&chars, 1), Some(6)); // -1.50
        assert_eq!(number_end(&chars, 7), Some(11)); // 2025
        assert_eq!(number_end(&chars, 11), None); // -: a separator
        assert_eq!(number_end(&chars, 12), Some(14)); // 01
        assert_eq!(number_end(&chars, 16), Some(18)); // +3, not +3.
        assert_eq!(number_end(&chars, 0), None);
        for (text, value) in [
            ("00003", "3"),
            ("3", "3"),
            ("000", "0"),
            ("-007.50", "-7.5"),
            ("+0.0", "0"),
            ("-0", "0"),
            ("+2.5", "2.5"),
            ("1700000000.00", "1700000000"),
        ] {
            assert_eq!(by_value(text), value, "{text}");
        }
    }

    #[test]
    fn globs_match_within_components_and_escape_metacharacters() {
        let mut g = Glob::new();
        g.lit("captures/")
            .star()
            .lit("/cam1")
            .ext(&BTreeSet::from(["png"]));
        assert_eq!(g.render(), "captures/*/cam1.png");
        assert!(g.matches("captures/000003/cam1.png"));
        assert!(!g.matches("captures/a/b/cam1.png"));
        assert!(!g.matches("captures/000003/cam10.png"));

        let mut d = Glob::new();
        d.lit("a/")
            .digit_star()
            .ext(&BTreeSet::from(["PNG", "png"]));
        assert_eq!(d.render(), "a/[0-9]*.[pP][nN][gG]");
        assert!(d.matches("a/3.PNG") && d.matches("a/3_x.png"));
        assert!(!d.matches("a/laser_3.png"));

        let mut e = Glob::new();
        e.lit("odd[1]*").star().ext(&BTreeSet::from(["png"]));
        assert_eq!(e.render(), "odd[[]1[]][*]*.png");
        assert!(e.matches("odd[1]*x.png"));
        assert_eq!(regex_escape("a.b(c)"), r"a\.b\(c\)");
    }
}
