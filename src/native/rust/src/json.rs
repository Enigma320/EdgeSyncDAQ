//! Minimal dependency-free JSON value, parser, and serializer.

use std::collections::BTreeMap;

use crate::error::{DaqError, Result};

/// Dynamic JSON value used by configuration, state, and summary files.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// JSON null.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON integer.
    Int(i64),
    /// JSON floating-point number.
    Float(f64),
    /// JSON string.
    Str(String),
    /// JSON array.
    Array(Vec<Value>),
    /// JSON object with deterministic key order.
    Object(BTreeMap<String, Value>),
}

impl Value {
    /// Return the member of an object by key.
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Return whether this is a JSON object.
    pub fn is_object(&self) -> bool {
        matches!(self, Value::Object(_))
    }


    /// Return whether this is JSON null.
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// Read an integer from an integer or integral float.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(value) => Some(*value),
            Value::Float(value) if value.is_finite() => Some(*value as i64),
            _ => None,
        }
    }

    /// Read a floating-point number from an integer or float.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(value) => Some(*value as f64),
            Value::Float(value) if value.is_finite() => Some(*value),
            _ => None,
        }
    }

    /// Read a string value.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(value) => Some(value.as_str()),
            _ => None,
        }
    }

    /// Read a boolean value.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// Borrow an array.
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Borrow an object.
    pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
        match self {
            Value::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Serialize this value to compact JSON text.
    pub fn stringify(&self) -> String {
        let mut output = String::new();
        self.write_to(&mut output, 0, false);
        output
    }

    /// Serialize this value to indented JSON text.
    pub fn stringify_pretty(&self) -> String {
        let mut output = String::new();
        self.write_to(&mut output, 0, true);
        output
    }

    fn write_to(&self, output: &mut String, indent: usize, pretty: bool) {
        match self {
            Value::Null => output.push_str("null"),
            Value::Bool(true) => output.push_str("true"),
            Value::Bool(false) => output.push_str("false"),
            Value::Int(value) => output.push_str(&value.to_string()),
            Value::Float(value) => {
                if value.is_finite() {
                    let text = format!("{value}");
                    output.push_str(&text);
                    if !text.contains('.') && !text.contains('e') && !text.contains('E') {
                        output.push_str(".0");
                    }
                } else {
                    output.push_str("null");
                }
            }
            Value::Str(value) => write_escaped(output, value),
            Value::Array(items) => {
                output.push('[');
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        output.push(',');
                    }
                    if pretty {
                        output.push('\n');
                        push_indent(output, indent + 2);
                    }
                    item.write_to(output, indent + 2, pretty);
                }
                if pretty && !items.is_empty() {
                    output.push('\n');
                    push_indent(output, indent);
                }
                output.push(']');
            }
            Value::Object(map) => {
                output.push('{');
                for (index, (key, value)) in map.iter().enumerate() {
                    if index > 0 {
                        output.push(',');
                    }
                    if pretty {
                        output.push('\n');
                        push_indent(output, indent + 2);
                    }
                    write_escaped(output, key);
                    output.push(':');
                    if pretty {
                        output.push(' ');
                    }
                    value.write_to(output, indent + 2, pretty);
                }
                if pretty && !map.is_empty() {
                    output.push('\n');
                    push_indent(output, indent);
                }
                output.push('}');
            }
        }
    }

    /// Parse JSON text into a value.
    pub fn parse(text: &str) -> Result<Value> {
        let mut parser = Parser {
            bytes: text.as_bytes(),
            pos: 0,
        };
        let value = parser.parse_value()?;
        parser.skip_whitespace();
        if parser.pos != parser.bytes.len() {
            return Err(DaqError::Json("trailing characters after JSON value".into()));
        }
        Ok(value)
    }
}

fn push_indent(output: &mut String, count: usize) {
    for _ in 0..count {
        output.push(' ');
    }
}

fn write_escaped(output: &mut String, text: &str) {
    output.push('"');
    for ch in text.chars() {
        match ch {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{08}' => output.push_str("\\b"),
            '\u{0c}' => output.push_str("\\f"),
            value if (value as u32) < 0x20 => {
                output.push_str(&format!("\\u{:04x}", value as u32));
            }
            value => output.push(value),
        }
    }
    output.push('"');
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_whitespace(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\n' | b'\r' | b'\t' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<Value> {
        self.skip_whitespace();
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", Value::Null),
            Some(b't') => self.parse_literal(b"true", Value::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", Value::Bool(false)),
            Some(b'"') => self.parse_string().map(Value::Str),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            _ => Err(DaqError::Json("unexpected token".into())),
        }
    }

    fn parse_literal(&mut self, literal: &[u8], value: Value) -> Result<Value> {
        if self.bytes.get(self.pos..self.pos + literal.len()) == Some(literal) {
            self.pos += literal.len();
            Ok(value)
        } else {
            Err(DaqError::Json("invalid literal".into()))
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.peek() != Some(b'"') {
            return Err(DaqError::Json("expected string".into()));
        }
        self.pos += 1;
        let mut output = String::new();
        while self.pos < self.bytes.len() {
            let byte = self.bytes[self.pos];
            self.pos += 1;
            match byte {
                b'"' => return Ok(output),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err(DaqError::Json("unterminated escape".into()));
                    }
                    let escape = self.bytes[self.pos];
                    self.pos += 1;
                    match escape {
                        b'"' => output.push('"'),
                        b'\\' => output.push('\\'),
                        b'/' => output.push('/'),
                        b'b' => output.push('\u{08}'),
                        b'f' => output.push('\u{0c}'),
                        b'n' => output.push('\n'),
                        b'r' => output.push('\r'),
                        b't' => output.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| DaqError::Json("invalid unicode escape".into()))?;
                            output.push(ch);
                        }
                        _ => return Err(DaqError::Json("invalid escape sequence".into())),
                    }
                }
                value if value < 0x20 => {
                    return Err(DaqError::Json("control character in string".into()));
                }
                value if value < 0x80 => output.push(value as char),
                _ => {
                    let start = self.pos - 1;
                    let width = if byte & 0xE0 == 0xC0 {
                        2
                    } else if byte & 0xF0 == 0xE0 {
                        3
                    } else if byte & 0xF8 == 0xF0 {
                        4
                    } else {
                        return Err(DaqError::Json("invalid UTF-8 sequence".into()));
                    };
                    if start + width > self.bytes.len() {
                        return Err(DaqError::Json("truncated UTF-8 sequence".into()));
                    }
                    let text = std::str::from_utf8(&self.bytes[start..start + width])
                        .map_err(|_| DaqError::Json("invalid UTF-8 sequence".into()))?;
                    output.push_str(text);
                    self.pos = start + width;
                }
            }
        }
        Err(DaqError::Json("unterminated string".into()))
    }

    fn parse_hex4(&mut self) -> Result<u32> {
        if self.pos + 4 > self.bytes.len() {
            return Err(DaqError::Json("truncated unicode escape".into()));
        }
        let mut value = 0u32;
        for _ in 0..4 {
            let byte = self.bytes[self.pos];
            self.pos += 1;
            let digit = match byte {
                b'0'..=b'9' => (byte - b'0') as u32,
                b'a'..=b'f' => (byte - b'a' + 10) as u32,
                b'A'..=b'F' => (byte - b'A' + 10) as u32,
                _ => return Err(DaqError::Json("invalid unicode escape".into())),
            };
            value = value * 16 + digit;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<Value> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(byte) = self.peek() {
            if byte.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            while let Some(byte) = self.peek() {
                if byte.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            while let Some(byte) = self.peek() {
                if byte.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| DaqError::Json("invalid number".into()))?;
        if is_float {
            let value: f64 = text
                .parse()
                .map_err(|_| DaqError::Json("invalid number".into()))?;
            if !value.is_finite() {
                return Err(DaqError::Json("non-finite number".into()));
            }
            Ok(Value::Float(value))
        } else {
            let value: i64 = text
                .parse()
                .map_err(|_| DaqError::Json("invalid integer".into()))?;
            Ok(Value::Int(value))
        }
    }

    fn parse_array(&mut self) -> Result<Value> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Value::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Value::Array(items));
                }
                _ => return Err(DaqError::Json("expected ',' or ']'".into())),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Value> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Object(map));
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            self.skip_whitespace();
            if self.peek() != Some(b':') {
                return Err(DaqError::Json("expected ':'".into()));
            }
            self.pos += 1;
            let value = self.parse_value()?;
            map.insert(key, value);
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Value::Object(map));
                }
                _ => return Err(DaqError::Json("expected ',' or '}'".into())),
            }
        }
    }
}
