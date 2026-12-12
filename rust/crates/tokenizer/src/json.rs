//! JSON values for the whole crate: the chat template's `tojson` form (Python's `json.dumps(value,
//! ensure_ascii=False)`), the compact form of tool-call arguments, and a strict parser.

use std::collections::HashSet;
use std::fmt::Write;
use std::mem;

/// The deepest nesting of arrays and objects a document may have, the most digits one number may have (the
/// integer digits for an integer; integer, fraction and exponent digits together for a float), the longest object
/// key and the longest string value in UTF-16 code units: the limits of the reader the wire format is defined by.
const MAX_DEPTH: usize = 500;
const MAX_NUMBER_DIGITS: usize = 1000;
const MAX_NAME_UNITS: usize = 50_000;
const MAX_STRING_UNITS: usize = 100_000_000;
/// The most keys of one object that the distinct reading compares one by one; past it the keys go into a set.
const LINEAR_KEY_LIMIT: usize = 8;

/// A JSON value whose objects keep their insertion order.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    /// An integer literal of any size; written as its canonical decimal digits.
    Integer(JsonInteger),
    /// A fractional or exponent literal; written as Python's `repr` of a float.
    Float(f64),
    String(String),
    /// A string that holds unpaired surrogates, as UTF-16 code units: a `String` cannot. Written with each
    /// unpaired unit as a `\uXXXX` escape in capitals and everything else as a `String` is.
    Utf16String(Vec<u16>),
    Array(Vec<JsonValue>),
    /// Members in the order they are written.
    Object(Vec<(String, JsonValue)>),
    /// An object with a key that holds an unpaired surrogate, every key as UTF-16 code units: a `String` cannot
    /// hold it. Members are in the order they are written, and a key is written as a `Utf16String` is.
    Utf16Object(Vec<(Vec<u16>, JsonValue)>),
}

/// An integer of any size, held as its canonical decimal digits: no leading zeros or plus sign, and zero is `0`
/// whatever its sign.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonInteger(String);

impl JsonInteger {
    /// The integer written as an optional `-` and decimal digits; `None` for any other text.
    pub fn parse(text: &str) -> Option<Self> {
        let (negative, digits) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text),
        };
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let digits = digits.trim_start_matches('0');
        Some(Self(match (digits.is_empty(), negative) {
            (true, _) => "0".to_owned(),
            (false, true) => format!("-{digits}"),
            (false, false) => digits.to_owned(),
        }))
    }

    /// The canonical decimal digits.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<i128> for JsonInteger {
    fn from(value: i128) -> Self {
        Self(value.to_string())
    }
}

impl From<u128> for JsonInteger {
    fn from(value: u128) -> Self {
        Self(value.to_string())
    }
}

impl JsonValue {
    /// The text of a value as the wire format spells it in a `param`: strings bare, lists as `[a, b]`, objects as
    /// `{k=v}`, integers by their canonical digits (zero has no sign) and doubles as `NaN`, `Infinity`, `-Infinity` or the shortest
    /// digits in the compact form.
    pub fn param_text(&self) -> String {
        match self {
            JsonValue::Null => "null".to_owned(),
            JsonValue::Bool(flag) => flag.to_string(),
            JsonValue::Integer(digits) => digits.as_str().to_owned(),
            JsonValue::Float(number) => compact_float(*number),
            JsonValue::String(text) => text.clone(),
            JsonValue::Utf16String(units) => String::from_utf16_lossy(units),
            JsonValue::Array(items) => {
                let items: Vec<String> = items.iter().map(JsonValue::param_text).collect();
                format!("[{}]", items.join(", "))
            }
            JsonValue::Object(members) => {
                let members: Vec<String> = members
                    .iter()
                    .map(|(key, value)| format!("{key}={}", value.param_text()))
                    .collect();
                format!("{{{}}}", members.join(", "))
            }
            JsonValue::Utf16Object(members) => {
                let members: Vec<String> = members
                    .iter()
                    .map(|(key, value)| format!("{}={}", String::from_utf16_lossy(key), value.param_text()))
                    .collect();
                format!("{{{}}}", members.join(", "))
            }
        }
    }

    /// The value as Python's `json.dumps(value, ensure_ascii=False)` writes it: `", "` and `": "` separators,
    /// insertion key order, only `"`, `\` and C0 controls escaped, non-finite floats as `Infinity`, `-Infinity`
    /// and `NaN`.
    pub fn to_python_json(&self) -> String {
        let mut out = String::new();
        self.write_python_json(&mut out);
        out
    }

    fn write_python_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
            Self::Integer(value) => out.push_str(value.as_str()),
            Self::Float(value) => out.push_str(&python_float(*value)),
            Self::String(text) => write_string(text, out),
            Self::Utf16String(units) => write_string(&String::from_utf16_lossy(units), out),
            Self::Array(items) => {
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    item.write_python_json(out);
                }
                out.push(']');
            }
            Self::Object(members) => {
                out.push('{');
                for (index, (key, value)) in members.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    write_string(key, out);
                    out.push_str(": ");
                    value.write_python_json(out);
                }
                out.push('}');
            }
            Self::Utf16Object(members) => {
                out.push('{');
                for (index, (key, value)) in members.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    write_string(&String::from_utf16_lossy(key), out);
                    out.push_str(": ");
                    value.write_python_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_string(text: &str, out: &mut String) {
    out.push('"');
    for value in text.chars() {
        match value {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            control if control < ' ' => {
                let _ = write!(out, "\\u{:04x}", u32::from(control));
            }
            other => out.push(other),
        }
    }
    out.push('"');
}

/// Python's `float.__repr__`: the shortest round-tripping digits, positional when the decimal exponent is in
/// [-4, 16), otherwise `d.ddde±XX`.
pub(crate) fn python_float(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.to_owned();
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value == 0.0 {
        return format!("{sign}0.0");
    }
    // `{:e}` writes the shortest digits that round-trip: `d[.ddd]e<exponent>`.
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    if (-4..16).contains(&exponent) {
        let positional = if exponent >= 0 {
            let integer_len = exponent as usize + 1;
            if digits.len() <= integer_len {
                format!("{digits}{}.0", "0".repeat(integer_len - digits.len()))
            } else {
                format!("{}.{}", &digits[..integer_len], &digits[integer_len..])
            }
        } else {
            format!("0.{}{digits}", "0".repeat((-exponent - 1) as usize))
        };
        return format!("{sign}{positional}");
    }
    let mantissa = if digits.len() == 1 {
        digits
    } else {
        format!("{}.{}", &digits[..1], &digits[1..])
    };
    let exponent_sign = if exponent < 0 { '-' } else { '+' };
    format!("{sign}{mantissa}e{exponent_sign}{:02}", exponent.abs())
}

impl JsonValue {
    /// The member `key` of an object.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(members) => members.iter().find(|(name, _)| name == key).map(|(_, value)| value),
            JsonValue::Utf16Object(members) => members
                .iter()
                .find(|(name, _)| name.iter().copied().eq(key.encode_utf16()))
                .map(|(_, value)| value),
            _ => None,
        }
    }

    /// The name of the value's JSON type; integers are `integer`, other numbers `number`.
    pub fn type_name(&self) -> &'static str {
        match self {
            JsonValue::Null => "null",
            JsonValue::Bool(_) => "boolean",
            JsonValue::Integer(_) => "integer",
            JsonValue::Float(_) => "number",
            JsonValue::String(_) | JsonValue::Utf16String(_) => "string",
            JsonValue::Array(_) => "array",
            JsonValue::Object(_) | JsonValue::Utf16Object(_) => "object",
        }
    }

    /// False when a number anywhere in the value is infinite or not a number.
    pub fn is_finite(&self) -> bool {
        match self {
            JsonValue::Float(number) => number.is_finite(),
            JsonValue::Array(items) => items.iter().all(JsonValue::is_finite),
            JsonValue::Object(members) => members.iter().all(|(_, value)| value.is_finite()),
            JsonValue::Utf16Object(members) => members.iter().all(|(_, value)| value.is_finite()),
            _ => true,
        }
    }

    /// Reads one whole document strictly; `None` when `text` is not exactly one JSON value. Integers of any
    /// length keep their digits; a repeated object key replaces the earlier value in place.
    pub fn parse(text: &str) -> Option<JsonValue> {
        JsonValue::read(text, false, false)
    }

    /// As [`parse`](JsonValue::parse), except that a string value with an unpaired surrogate escape keeps it, as a
    /// [`JsonValue::Utf16String`]. An object with such a key keeps it too: the object is a
    /// [`JsonValue::Utf16Object`], so a caller that inspects objects must match both `Object` and `Utf16Object`.
    pub fn parse_keeping_unpaired(text: &str) -> Option<JsonValue> {
        JsonValue::read(text, false, true)
    }

    /// As [`parse`](JsonValue::parse), except that an object with a repeated key is not a document: `None`. This is
    /// the reading that decides whether a model's answer is JSON.
    pub fn parse_distinct(text: &str) -> Option<JsonValue> {
        JsonValue::read(text, true, false)
    }

    fn read(text: &str, distinct: bool, keep_unpaired: bool) -> Option<JsonValue> {
        JsonValue::read_limited(text, distinct, keep_unpaired, MAX_STRING_UNITS)
    }

    /// The reading with the longest string value it accepts, in UTF-16 code units, given.
    fn read_limited(text: &str, distinct: bool, keep_unpaired: bool, max_string_units: usize) -> Option<JsonValue> {
        let mut parser = Parser {
            text,
            position: 0,
            distinct,
            keep_unpaired,
            max_string_units,
            lone: Vec::new(),
        };
        parser.skip_space();
        let value = parser.value(0)?;
        parser.skip_space();
        (parser.position == text.len()).then_some(value)
    }

    /// The text of a value written in the compact form, as a string value that keeps its unpaired surrogates: the
    /// compact form writes one as a `\uD800`-style escape, and no other escape in that range, so every such escape
    /// in `text` stands for the unit alone. The escape is then written as is, not with its backslash escaped, when
    /// the string is itself written. Text without such an escape is an ordinary string value.
    ///
    /// This relies on one invariant of the compact writer: it writes `\u` only for the control characters below
    /// 0020 and for an unpaired surrogate, never for any other character.
    pub fn from_compact_text(text: &str) -> JsonValue {
        if !text.contains("\\u") {
            return JsonValue::String(text.to_owned());
        }
        let mut units = Vec::with_capacity(text.len());
        let mut found = false;
        let mut rest = text;
        while let Some(value) = rest.chars().next() {
            if value == '\\' {
                if let Some(unit) = unpaired_escape(rest) {
                    units.push(unit);
                    found = true;
                    rest = &rest[6..];
                    continue;
                }
                // Any other escape is two characters; the second may be a backslash that starts nothing.
                let width = rest.chars().take(2).map(char::len_utf8).sum::<usize>();
                units.extend(rest[..width].encode_utf16());
                rest = &rest[width..];
                continue;
            }
            let mut buffer = [0; 2];
            units.extend_from_slice(value.encode_utf16(&mut buffer));
            rest = &rest[value.len_utf8()..];
        }
        if found {
            JsonValue::Utf16String(units)
        } else {
            JsonValue::String(text.to_owned())
        }
    }

    /// The text of an error message as a string value. When `cut` is the high surrogate an excerpt left alone by
    /// cutting a character in two, the message holds the excerpt without it, and the unit is written just before the
    /// message's last `...'`. Without a cut, or when the message has no such place, it is an ordinary string value.
    pub fn from_message_text(text: &str, cut: Option<u16>) -> JsonValue {
        let Some((unit, place)) = cut.zip(text.rfind("...'")) else {
            return JsonValue::String(text.to_owned());
        };
        let mut units: Vec<u16> = text[..place].encode_utf16().collect();
        units.push(unit);
        units.extend(text[place..].encode_utf16());
        JsonValue::Utf16String(units)
    }

    /// The compact form: no spaces, escapes in capitals, other numbers
    /// with a point and at least one digit after it (`1.0E10`, positional from `1e-3` up to `1e7`).
    pub fn to_compact_string(&self) -> String {
        let mut json = String::new();
        self.write_compact(&mut json);
        json
    }

    fn write_compact(&self, json: &mut String) {
        match self {
            JsonValue::Null => json.push_str("null"),
            JsonValue::Bool(flag) => json.push_str(if *flag { "true" } else { "false" }),
            JsonValue::Integer(digits) => json.push_str(digits.as_str()),
            JsonValue::Float(number) => json.push_str(&compact_float(*number)),
            JsonValue::String(text) => write_compact_string(text, json),
            JsonValue::Utf16String(units) => write_compact_units(units, json),
            JsonValue::Array(items) => {
                json.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        json.push(',');
                    }
                    item.write_compact(json);
                }
                json.push(']');
            }
            JsonValue::Object(members) => {
                json.push('{');
                for (index, (key, value)) in members.iter().enumerate() {
                    if index > 0 {
                        json.push(',');
                    }
                    write_compact_string(key, json);
                    json.push(':');
                    value.write_compact(json);
                }
                json.push('}');
            }
            JsonValue::Utf16Object(members) => {
                json.push('{');
                for (index, (key, value)) in members.iter().enumerate() {
                    if index > 0 {
                        json.push(',');
                    }
                    write_compact_units(key, json);
                    json.push(':');
                    value.write_compact(json);
                }
                json.push('}');
            }
        }
    }
}

/// The surrogate code unit of a `\uXXXX` escape at the start of `text`, when it is one.
fn unpaired_escape(text: &str) -> Option<u16> {
    let digits = text.strip_prefix("\\u")?.get(..4)?;
    if !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    u16::from_str_radix(digits, 16)
        .ok()
        .filter(|unit| (0xd800..0xe000).contains(unit))
}

/// Appends a member, replacing the value of a key already present.
pub fn put(members: &mut Vec<(String, JsonValue)>, key: String, value: JsonValue) {
    match members.iter_mut().find(|(name, _)| *name == key) {
        Some(member) => member.1 = value,
        None => members.push((key, value)),
    }
}

/// Quotes a string for the compact form: `"`, `\` and the controls are escaped, the latter with capital hex digits.
fn write_compact_string(text: &str, json: &mut String) {
    json.push('"');
    for value in text.chars() {
        write_compact_char(value, json);
    }
    json.push('"');
}

/// Quotes UTF-16 code units for the compact form; an unpaired surrogate is written as its escape, in capitals.
fn write_compact_units(units: &[u16], json: &mut String) {
    json.push('"');
    for unit in char::decode_utf16(units.iter().copied()) {
        match unit {
            Ok(value) => write_compact_char(value, json),
            Err(unpaired) => {
                let _ = write!(json, "\\u{:04X}", unpaired.unpaired_surrogate());
            }
        }
    }
    json.push('"');
}

fn write_compact_char(value: char, json: &mut String) {
    match value {
        '"' => json.push_str("\\\""),
        '\\' => json.push_str("\\\\"),
        '\n' => json.push_str("\\n"),
        '\r' => json.push_str("\\r"),
        '\t' => json.push_str("\\t"),
        '\u{8}' => json.push_str("\\b"),
        '\u{c}' => json.push_str("\\f"),
        value if value < ' ' => {
            let _ = write!(json, "\\u{:04X}", u32::from(value));
        }
        value => json.push(value),
    }
}

/// The decimal digits and exponent a positive finite double is printed with: the shortest digits that read back as the
/// same double, but at least two. When the shortest is a single digit, the two-digit decimal nearest the double is
/// used instead (the smallest subnormal prints as `4.9E-324`, not `5E-324`), and when the double lies exactly halfway
/// between two candidates, the one with the even last digit.
fn print_digits(number: f64) -> (String, i32) {
    let split = |scientific: &str| {
        let (mantissa, exponent) = scientific.split_once('e').unwrap_or((scientific, "0"));
        let digits: String = mantissa.chars().filter(|value| *value != '.').collect();
        (digits, exponent.parse().unwrap_or(0))
    };
    let mut shortest = split(&format!("{number:e}"));
    if let Some(even) = nearest_even_of_a_tie(number, &shortest.0) {
        shortest = (even, shortest.1);
    }
    if shortest.0.len() == 1 {
        let nearest = format!("{number:.1e}");
        if nearest.parse::<f64>().is_ok_and(|read| read == number) {
            let (digits, exponent) = split(&nearest);
            // A zero second digit adds nothing: `1.0e-3` is the digit 1.
            return (digits.trim_end_matches('0').to_owned(), exponent);
        }
    }
    shortest
}

/// When the double lies exactly halfway between two decimals of the length of `digits`, the one of them that ends in
/// an even digit, if it reads back as the double: the shortest digits may be the other one.
fn nearest_even_of_a_tie(number: f64, digits: &str) -> Option<String> {
    let length = digits.len();
    // A tie shows as a five followed by zeros however far one looks, so a cheap look past the cut rules out nearly
    // every double; only a double that passes is decided from its whole expansion, which has at most 767 digits.
    let tie_at = |places: usize| -> Option<(String, String)> {
        let exact = format!("{number:.places$e}");
        let (mantissa, exponent) = exact.split_once('e')?;
        let wide: String = mantissa.chars().filter(|value| *value != '.').collect();
        let halfway = wide.as_bytes()[length] == b'5' && wide[length + 1..].bytes().all(|value| value == b'0');
        halfway.then(|| (wide, exponent.to_owned()))
    };
    tie_at(length + 30)?;
    let (wide, exponent) = tie_at(800)?;
    let reads_back = |digits: &str| {
        format!("{}.{}e{exponent}", &digits[..1], &digits[1..])
            .parse::<f64>()
            .is_ok_and(|read| read == number)
    };
    let lower = &wide[..length];
    if lower.as_bytes()[length - 1].is_multiple_of(2) {
        return reads_back(lower).then(|| lower.to_owned());
    }
    let mut upper = lower.as_bytes().to_vec();
    for digit in upper.iter_mut().rev() {
        if *digit == b'9' {
            *digit = b'0';
        } else {
            *digit += 1;
            let upper = String::from_utf8(upper).ok()?;
            return reads_back(&upper).then_some(upper);
        }
    }
    None
}

/// A double in the form above; the non-finite values are `NaN`, `Infinity` and `-Infinity`.
fn compact_float(number: f64) -> String {
    if number.is_nan() {
        return "NaN".to_owned();
    }
    if number.is_infinite() {
        return if number > 0.0 { "Infinity" } else { "-Infinity" }.to_owned();
    }
    if number == 0.0 {
        return if number.is_sign_negative() { "-0.0" } else { "0.0" }.to_string();
    }
    let (digits, exponent) = print_digits(number.abs());
    let sign = if number < 0.0 { "-" } else { "" };
    if (-3..7).contains(&exponent) {
        let point = exponent + 1;
        let body = if point <= 0 {
            format!("0.{}{}", "0".repeat(usize::try_from(-point).unwrap_or(0)), digits)
        } else {
            let point = usize::try_from(point).unwrap_or(0);
            if digits.len() <= point {
                format!("{}{}.0", digits, "0".repeat(point - digits.len()))
            } else {
                format!("{}.{}", &digits[..point], &digits[point..])
            }
        };
        format!("{sign}{body}")
    } else {
        let fraction = if digits.len() > 1 { &digits[1..] } else { "0" };
        format!("{sign}{}.{fraction}E{exponent}", &digits[..1])
    }
}

struct Parser<'a> {
    text: &'a str,
    position: usize,
    /// A repeated object key ends the parse.
    distinct: bool,
    /// String values and object keys keep unpaired surrogates as UTF-16 code units.
    keep_unpaired: bool,
    /// The longest string value, in UTF-16 code units; a longer one ends the parse.
    max_string_units: usize,
    /// The lone surrogates of the string last read, as the byte offset in its text where each one was replaced
    /// and its code unit.
    lone: Vec<(usize, u16)>,
}

/// The UTF-16 code units of a string read with lone surrogates replaced: `lone` gives, by byte offset in `text`, the
/// unit each replacement character stood for.
fn units_of(text: &str, lone: &[(usize, u16)]) -> Vec<u16> {
    let mut units = Vec::with_capacity(text.len());
    let mut unpaired = lone.iter().copied().peekable();
    for (offset, value) in text.char_indices() {
        match unpaired.next_if(|(at, _)| *at == offset) {
            Some((_, unit)) => units.push(unit),
            None => {
                let mut buffer = [0; 2];
                units.extend_from_slice(value.encode_utf16(&mut buffer));
            }
        }
    }
    units
}

/// A key as the strict reading tells keys apart: its text and where lone surrogates stood in it, so that two
/// different lone surrogates, or one and a literal U+FFFD, are different keys.
type KeyIdentity = (String, Vec<(usize, u16)>);

/// The keys an object has had so far, for the strict reading: a short list while it is small, a set beyond.
#[derive(Default)]
struct SeenKeys {
    few: Vec<KeyIdentity>,
    many: HashSet<KeyIdentity>,
}

impl SeenKeys {
    /// Records `key`; false when the object already had it.
    fn insert(&mut self, key: KeyIdentity) -> bool {
        if !self.many.is_empty() {
            return self.many.insert(key);
        }
        if self.few.contains(&key) {
            return false;
        }
        if self.few.len() < LINEAR_KEY_LIMIT {
            self.few.push(key);
        } else {
            self.many = self.few.drain(..).collect();
            self.many.insert(key);
        }
        true
    }
}

impl Parser<'_> {
    fn rest(&self) -> &str {
        &self.text[self.position..]
    }

    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.position).copied()
    }

    fn skip_space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.position += 1;
        }
    }

    fn literal(&mut self, word: &str, value: JsonValue) -> Option<JsonValue> {
        if self.rest().starts_with(word) {
            self.position += word.len();
            Some(value)
        } else {
            None
        }
    }

    fn value(&mut self, depth: usize) -> Option<JsonValue> {
        match self.peek()? {
            b'n' => self.literal("null", JsonValue::Null),
            b't' => self.literal("true", JsonValue::Bool(true)),
            b'f' => self.literal("false", JsonValue::Bool(false)),
            b'"' => self.string_value(),
            b'[' => self.array(depth),
            b'{' => self.object(depth),
            b'-' | b'0'..=b'9' => self.number(),
            _ => None,
        }
    }

    fn array(&mut self, depth: usize) -> Option<JsonValue> {
        if depth >= MAX_DEPTH {
            return None;
        }
        self.position += 1;
        let mut items = Vec::new();
        self.skip_space();
        if self.peek()? == b']' {
            self.position += 1;
            return Some(JsonValue::Array(items));
        }
        loop {
            self.skip_space();
            items.push(self.value(depth + 1)?);
            self.skip_space();
            match self.peek()? {
                b',' => self.position += 1,
                b']' => {
                    self.position += 1;
                    return Some(JsonValue::Array(items));
                }
                _ => return None,
            }
        }
    }

    fn object(&mut self, depth: usize) -> Option<JsonValue> {
        if depth >= MAX_DEPTH {
            return None;
        }
        self.position += 1;
        let mut members: Vec<(String, JsonValue)> = Vec::new();
        // When unpaired surrogates are kept: the units of each member's key that holds one, in step with `members`.
        let mut wide: Vec<Option<Vec<u16>>> = Vec::new();
        let mut seen = SeenKeys::default();
        self.skip_space();
        if self.peek()? == b'}' {
            self.position += 1;
            return Some(JsonValue::Object(members));
        }
        loop {
            self.skip_space();
            if self.peek()? != b'"' {
                return None;
            }
            let key = self.string()?;
            let lone = mem::take(&mut self.lone);
            let units = (self.keep_unpaired && !lone.is_empty()).then(|| units_of(&key, &lone));
            if key.len() > 3 * MAX_NAME_UNITS || key.encode_utf16().count() > MAX_NAME_UNITS {
                return None;
            }
            self.skip_space();
            if self.peek()? != b':' {
                return None;
            }
            self.position += 1;
            self.skip_space();
            let value = self.value(depth + 1)?;
            if self.distinct {
                if !seen.insert((key.clone(), lone)) {
                    return None;
                }
                members.push((key, value));
                if self.keep_unpaired {
                    wide.push(units);
                }
            } else if self.keep_unpaired {
                // A key is the same key only when its units are.
                match (0..members.len()).find(|&at| members[at].0 == key && wide[at] == units) {
                    Some(at) => members[at].1 = value,
                    None => {
                        members.push((key, value));
                        wide.push(units);
                    }
                }
            } else {
                put(&mut members, key, value);
            }
            self.skip_space();
            match self.peek()? {
                b',' => self.position += 1,
                b'}' => {
                    self.position += 1;
                    if wide.iter().all(Option::is_none) {
                        return Some(JsonValue::Object(members));
                    }
                    let members = members
                        .into_iter()
                        .zip(wide)
                        .map(|((key, value), units)| (units.unwrap_or_else(|| key.encode_utf16().collect()), value))
                        .collect();
                    return Some(JsonValue::Utf16Object(members));
                }
                _ => return None,
            }
        }
    }

    fn digits(&mut self) -> usize {
        let start = self.position;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.position += 1;
        }
        self.position - start
    }

    fn number(&mut self) -> Option<JsonValue> {
        let start = self.position;
        let mut digit_count = 0;
        if self.peek() == Some(b'-') {
            self.position += 1;
        }
        match self.peek()? {
            b'0' => self.position += 1,
            b'1'..=b'9' => {
                digit_count += self.digits();
            }
            _ => return None,
        }
        if digit_count == 0 {
            digit_count = 1;
        }
        let mut integer = true;
        if self.peek() == Some(b'.') {
            integer = false;
            self.position += 1;
            let fraction = self.digits();
            if fraction == 0 {
                return None;
            }
            digit_count += fraction;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            integer = false;
            self.position += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.position += 1;
            }
            let exponent = self.digits();
            if exponent == 0 {
                return None;
            }
            digit_count += exponent;
        }
        if digit_count > MAX_NUMBER_DIGITS {
            return None;
        }
        let literal = &self.text[start..self.position];
        if integer {
            return JsonInteger::parse(literal).map(JsonValue::Integer);
        }
        literal.parse::<f64>().ok().map(JsonValue::Float)
    }

    fn hex4(&mut self) -> Option<u32> {
        let digits = self.rest().get(..4)?;
        if !digits.bytes().all(|value| value.is_ascii_hexdigit()) {
            return None;
        }
        let unit = u32::from_str_radix(digits, 16).ok()?;
        self.position += 4;
        Some(unit)
    }

    /// A string value: a `String`, or UTF-16 units when it holds unpaired surrogates and those are kept.
    fn string_value(&mut self) -> Option<JsonValue> {
        let text = self.string()?;
        if !self.keep_unpaired || self.lone.is_empty() {
            return Some(JsonValue::String(text));
        }
        Some(JsonValue::Utf16String(units_of(&text, &self.lone)))
    }

    fn string(&mut self) -> Option<String> {
        self.position += 1;
        self.lone.clear();
        let mut text = String::new();
        loop {
            let value = self.rest().chars().next()?;
            self.position += value.len_utf8();
            match value {
                '"' => {
                    let too_long =
                        text.len() > self.max_string_units && text.encode_utf16().count() > self.max_string_units;
                    return (!too_long).then_some(text);
                }
                '\\' => {
                    let escape = self.rest().chars().next()?;
                    self.position += escape.len_utf8();
                    match escape {
                        '"' | '\\' | '/' => text.push(escape),
                        'b' => text.push('\u{8}'),
                        'f' => text.push('\u{c}'),
                        'n' => text.push('\n'),
                        'r' => text.push('\r'),
                        't' => text.push('\t'),
                        'u' => {
                            let unit = self.hex4()?;
                            let scalar = self.scalar(unit)?;
                            if scalar == '\u{fffd}' && (0xd800..0xe000).contains(&unit) {
                                self.lone.push((text.len(), unit as u16));
                            }
                            text.push(scalar);
                        }
                        _ => return None,
                    }
                }
                value if value < ' ' => return None,
                value => text.push(value),
            }
        }
    }

    /// The character of a `\u` escape; a high surrogate takes the low one that follows, and a surrogate left
    /// alone becomes U+FFFD.
    fn scalar(&mut self, unit: u32) -> Option<char> {
        if (0xd800..0xdc00).contains(&unit) && self.rest().starts_with("\\u") {
            let saved = self.position;
            self.position += 2;
            match self.hex4() {
                Some(low) if (0xdc00..0xe000).contains(&low) => {
                    return char::from_u32(0x10000 + ((unit - 0xd800) << 10) + (low - 0xdc00));
                }
                _ => self.position = saved,
            }
        }
        Some(char::from_u32(unit).unwrap_or('\u{fffd}'))
    }
}

#[cfg(test)]
#[path = "../tests/unit/json.rs"]
mod tests;
