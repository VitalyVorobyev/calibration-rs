//! The YAML the interchange formats need: a small tree over the parser's
//! events, a reader that remembers which keys nobody asked for, and the
//! number form the writers use.

use saphyr_parser::{Event, Parser, ScalarStyle, ScanError, Span, StrInput};

use super::InterchangeError;

/// How deep collections may nest; the three formats need four levels.
const MAX_DEPTH: usize = 32;

/// A value of the file.
#[derive(Debug, Clone)]
enum Node {
    /// A scalar's text, and whether it was written without quotes.
    Scalar {
        text: String,
        plain: bool,
    },
    Sequence(Vec<Node>),
    Mapping(Vec<(String, Node)>),
}

/// The one document of `text`, a mapping. `file` names it in errors.
///
/// An alias, a duplicate key and a second document are errors: none has a
/// place in a calibration file, and each makes a value come from somewhere
/// its reader does not see.
pub(super) fn parse<'a>(file: &'a str, text: &'a str) -> Result<Keys<'a>, InterchangeError> {
    let mut tree = Tree {
        file,
        events: Parser::new_from_str(text),
    };
    let mut root = None;
    loop {
        let (event, span) = tree.next()?;
        match event {
            Event::StreamEnd => break,
            Event::StreamStart | Event::DocumentEnd | Event::Nothing => {}
            Event::DocumentStart(_) if root.is_some() => {
                return Err(tree.error(span, "the file holds a second document"));
            }
            Event::DocumentStart(_) => {}
            event => root = Some(tree.node(event, span, 0)?),
        }
    }
    match root {
        Some(Node::Mapping(entries)) => Ok(Keys::new(file, String::new(), entries)),
        _ => Err(InterchangeError::Yaml {
            file: file.to_string(),
            line: 1,
            message: "the file is not a mapping of keys to values".into(),
        }),
    }
}

/// The parser's events, turned into nodes.
struct Tree<'a> {
    file: &'a str,
    events: Parser<'a, StrInput<'a>>,
}

impl<'a> Tree<'a> {
    fn error(&self, span: Span, message: impl Into<String>) -> InterchangeError {
        InterchangeError::Yaml {
            file: self.file.to_string(),
            line: span.start.line(),
            message: message.into(),
        }
    }

    fn next(&mut self) -> Result<(Event<'a>, Span), InterchangeError> {
        let scan = |e: ScanError| InterchangeError::Yaml {
            file: self.file.to_string(),
            line: e.marker().line(),
            message: e.info().to_string(),
        };
        match self.events.next_event() {
            Some(event) => event.map_err(scan),
            // Only after the end of the stream, which `parse` stops at.
            None => Ok((Event::StreamEnd, Span::default())),
        }
    }

    /// The node that starts with `event`.
    fn node(
        &mut self,
        event: Event<'a>,
        span: Span,
        depth: usize,
    ) -> Result<Node, InterchangeError> {
        if depth > MAX_DEPTH {
            return Err(self.error(span, format!("nested deeper than {MAX_DEPTH} levels")));
        }
        match event {
            Event::Scalar(text, style, _, _) => Ok(Node::Scalar {
                text: text.into_owned(),
                plain: style == ScalarStyle::Plain,
            }),
            Event::SequenceStart(..) => {
                let mut items = Vec::new();
                loop {
                    let (event, span) = self.next()?;
                    if matches!(event, Event::SequenceEnd) {
                        return Ok(Node::Sequence(items));
                    }
                    items.push(self.node(event, span, depth + 1)?);
                }
            }
            Event::MappingStart(..) => {
                let mut entries: Vec<(String, Node)> = Vec::new();
                loop {
                    let (event, span) = self.next()?;
                    if matches!(event, Event::MappingEnd) {
                        return Ok(Node::Mapping(entries));
                    }
                    let Node::Scalar { text: key, .. } = self.node(event, span, depth + 1)? else {
                        return Err(self.error(span, "a key is not a plain name"));
                    };
                    if entries.iter().any(|(other, _)| *other == key) {
                        return Err(self.error(span, format!("the key `{key}` is given twice")));
                    }
                    let (event, span) = self.next()?;
                    let value = self.node(event, span, depth + 1)?;
                    entries.push((key, value));
                }
            }
            Event::Alias(_) => Err(self.error(span, "an alias (`*name`) is not read")),
            _ => Err(self.error(span, "the file ends inside a value")),
        }
    }
}

/// A mapping whose keys are taken one by one; what is left was not read.
pub(super) struct Keys<'a> {
    file: &'a str,
    /// Where the mapping is in the file: empty, or `cam0.`.
    path: String,
    /// The names of every key, for the error of a missing one.
    names: Vec<String>,
    entries: Vec<(String, Node)>,
    /// Keys not read of mappings already taken (`camera_matrix.note`).
    nested: Vec<String>,
}

/// A matrix as OpenCV and ROS write one: its size and its values by rows.
struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl<'a> Keys<'a> {
    fn new(file: &'a str, path: String, entries: Vec<(String, Node)>) -> Self {
        Self {
            file,
            path,
            names: entries.iter().map(|(name, _)| name.clone()).collect(),
            entries,
            nested: Vec::new(),
        }
    }

    pub(super) fn names(&self) -> &[String] {
        &self.names
    }

    pub(super) fn has(&self, key: &str) -> bool {
        self.names.iter().any(|name| name == key)
    }

    /// The keys nobody took, in the file's order.
    pub(super) fn unread(self) -> Vec<String> {
        self.entries
            .into_iter()
            .map(|(name, _)| name)
            .chain(self.nested)
            .collect()
    }

    /// An error about the value of `key`.
    pub(super) fn invalid(&self, key: &str, message: impl Into<String>) -> InterchangeError {
        InterchangeError::InvalidValue {
            file: self.file.to_string(),
            key: format!("{}{key}", self.path),
            message: message.into(),
        }
    }

    fn take(&mut self, key: &str) -> Option<Node> {
        let index = self.entries.iter().position(|(name, _)| name == key)?;
        Some(self.entries.remove(index).1)
    }

    fn require(&mut self, key: &str) -> Result<Node, InterchangeError> {
        self.take(key).ok_or_else(|| InterchangeError::MissingKey {
            file: self.file.to_string(),
            key: format!("{}{key}", self.path),
            found: self.names.clone(),
        })
    }

    /// The mapping at `key`. Its unread keys are the caller's to collect.
    pub(super) fn mapping(&mut self, key: &str) -> Result<Keys<'a>, InterchangeError> {
        match self.require(key)? {
            Node::Mapping(entries) => Ok(Keys::new(
                self.file,
                format!("{}{key}.", self.path),
                entries,
            )),
            _ => Err(self.invalid(key, "is not a mapping")),
        }
    }

    pub(super) fn text(&mut self, key: &str) -> Result<String, InterchangeError> {
        match self.require(key)? {
            Node::Scalar { text, .. } => Ok(text),
            _ => Err(self.invalid(key, "is not a text")),
        }
    }

    /// A whole number that is not negative.
    pub(super) fn count(&mut self, key: &str) -> Result<u32, InterchangeError> {
        let node = self.require(key)?;
        self.as_count(key, &node)
    }

    fn as_count(&self, key: &str, node: &Node) -> Result<u32, InterchangeError> {
        match node {
            Node::Scalar { text, plain: true } => text.parse().ok(),
            _ => None,
        }
        .ok_or_else(|| self.invalid(key, "is not a whole number"))
    }

    fn as_number(&self, key: &str, node: &Node) -> Result<f64, InterchangeError> {
        let Node::Scalar { text, plain: true } = node else {
            return Err(self.invalid(key, "holds something that is not a number"));
        };
        // `f64::from_str` also takes `inf` and `nan`, which no camera has.
        text.parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
            .ok_or_else(|| self.invalid(key, format!("{text:?} is not a finite number")))
    }

    fn as_numbers(&self, key: &str, node: &Node) -> Result<Vec<f64>, InterchangeError> {
        match node {
            Node::Sequence(items) => items.iter().map(|item| self.as_number(key, item)).collect(),
            _ => Err(self.invalid(key, "is not a list of numbers")),
        }
    }

    /// A list of numbers.
    pub(super) fn numbers(&mut self, key: &str) -> Result<Vec<f64>, InterchangeError> {
        let node = self.require(key)?;
        self.as_numbers(key, &node)
    }

    /// `[width, height]`, a list of two whole numbers.
    pub(super) fn size(&mut self, key: &str) -> Result<[u32; 2], InterchangeError> {
        let node = self.require(key)?;
        match &node {
            Node::Sequence(items) if items.len() == 2 => Ok([
                self.as_count(key, &items[0])?,
                self.as_count(key, &items[1])?,
            ]),
            _ => Err(self.invalid(key, "is not a width and a height")),
        }
    }

    /// Four rows of four numbers.
    pub(super) fn transform(&mut self, key: &str) -> Result<[[f64; 4]; 4], InterchangeError> {
        let node = self.require(key)?;
        let shape = || self.invalid(key, "is not four rows of four numbers");
        let Node::Sequence(rows) = &node else {
            return Err(shape());
        };
        let rows = rows
            .iter()
            .map(|row| <[f64; 4]>::try_from(self.as_numbers(key, row)?).map_err(|_| shape()))
            .collect::<Result<Vec<_>, _>>()?;
        <[[f64; 4]; 4]>::try_from(rows).map_err(|_| shape())
    }

    /// A matrix of `rows`, `cols` and `data` (and OpenCV's `dt`).
    fn matrix(&mut self, key: &str) -> Result<Matrix, InterchangeError> {
        let mut fields = self.mapping(key)?;
        let rows = fields.count("rows")? as usize;
        let cols = fields.count("cols")? as usize;
        if fields.has("dt") {
            let dt = fields.text("dt")?;
            if !matches!(dt.as_str(), "d" | "f") {
                return Err(fields.invalid("dt", format!("{dt:?} is not `d` or `f`")));
            }
        }
        let data = fields.numbers("data")?;
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(self.invalid(
                key,
                format!("is {rows}×{cols} but holds {} values", data.len()),
            ));
        }
        self.nested.extend(
            fields
                .unread()
                .into_iter()
                .map(|name| format!("{key}.{name}")),
        );
        Ok(Matrix { rows, cols, data })
    }

    /// The values of a matrix of one row or one column.
    pub(super) fn vector(&mut self, key: &str) -> Result<Vec<f64>, InterchangeError> {
        let m = self.matrix(key)?;
        if m.rows != 1 && m.cols != 1 {
            return Err(self.invalid(
                key,
                format!("is {}×{}, not one row or one column", m.rows, m.cols),
            ));
        }
        Ok(m.data)
    }

    /// A matrix of exactly `R`×`C`.
    pub(super) fn matrix_of<const R: usize, const C: usize>(
        &mut self,
        key: &str,
    ) -> Result<[[f64; C]; R], InterchangeError> {
        let m = self.matrix(key)?;
        if (m.rows, m.cols) != (R, C) {
            return Err(self.invalid(key, format!("is {}×{}, not {R}×{C}", m.rows, m.cols)));
        }
        Ok(std::array::from_fn(|r| {
            std::array::from_fn(|c| m.data[r * C + c])
        }))
    }
}

/// `value` as the shortest text that reads back to the same `f64`, with a
/// decimal point and a signed exponent of at least two digits
/// (`1.0e-07`): PyYAML, which Kalibr reads with, takes `1e-7` and `1.0e16`
/// as strings.
pub(super) fn number(value: f64) -> String {
    let text = format!("{value:?}");
    let Some((mantissa, exponent)) = text.split_once('e') else {
        return text;
    };
    let point = if mantissa.contains('.') { "" } else { ".0" };
    let (sign, digits) = match exponent.strip_prefix('-') {
        Some(digits) => ('-', digits),
        None => ('+', exponent),
    };
    format!("{mantissa}{point}e{sign}{digits:0>2}")
}

/// `values` as a flow list, `[1.0, 2.0]`.
pub(super) fn list(values: &[f64]) -> String {
    let items: Vec<String> = values.iter().map(|v| number(*v)).collect();
    format!("[{}]", items.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(text: &str) -> String {
        match parse("f.yaml", text) {
            Ok(_) => panic!("{text:?} was read"),
            Err(e) => {
                assert!(matches!(e, InterchangeError::Yaml { .. }), "{e:?}");
                e.to_string()
            }
        }
    }

    #[test]
    fn what_hides_a_values_source_is_an_error() {
        assert!(message("a: &x 1\nb: *x\n").contains("alias"));
        assert!(message("a: 1\nb: 2\na: 3\n").contains("line 3"));
        assert!(message("a: {b: 1, b: 2}\n").contains("twice"));
        assert!(message("---\na: 1\n---\nb: 1\n").contains("second document"));
        assert!(message("- 1\n- 2\n").contains("mapping"));
        assert!(message("").contains("mapping"));
        assert!(message("a: [1, 2\n").contains("f.yaml"));
        assert!(message(&format!("a: {}1{}\n", "[".repeat(60), "]".repeat(60))).contains("deeper"));
    }

    #[test]
    fn a_number_is_an_unquoted_finite_one() {
        let read = |text: &str| parse("f", &format!("a: [{text}]")).unwrap().numbers("a");
        assert_eq!(
            read("1., .5, -2.5e+03, 7, 1e-7").unwrap(),
            [1.0, 0.5, -2500.0, 7.0, 1e-7]
        );
        for bad in ["'1.0'", ".nan", "nan", ".Inf", "inf", "0x10", "one", "[1]"] {
            assert!(read(bad).is_err(), "{bad} was read");
        }
    }

    #[test]
    fn a_missing_key_lists_the_keys_found() {
        let mut keys = parse("f.yaml", "Camera_Matrix: 1\nother: 2\n").unwrap();
        let error = keys.numbers("camera_matrix").unwrap_err().to_string();
        assert!(error.contains("Camera_Matrix, other"), "{error}");
        assert_eq!(keys.unread(), ["Camera_Matrix", "other"]);
    }

    #[test]
    fn numbers_have_a_point_and_a_signed_exponent() {
        for (value, text) in [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (0.1, "0.1"),
            (1e-7, "1.0e-07"),
            (-2.5e-9, "-2.5e-09"),
            (1e16, "1.0e+16"),
            (1.797_693_134_862_315_7e308, "1.7976931348623157e+308"),
            (5e-324, "5.0e-324"),
        ] {
            assert_eq!(number(value), text);
            assert_eq!(text.parse::<f64>().unwrap().to_bits(), value.to_bits());
        }
        // Over the exponents, bit for bit.
        for exponent in -320..=307 {
            for mantissa in [1.0, 1.234_567_890_123_456_7, 9.999_999_999_999_998] {
                let value = format!("{mantissa}e{exponent}").parse::<f64>().unwrap();
                let text = number(value);
                assert!(text.contains('.'), "{text}");
                assert_eq!(text.parse::<f64>().unwrap().to_bits(), value.to_bits());
            }
        }
    }
}
