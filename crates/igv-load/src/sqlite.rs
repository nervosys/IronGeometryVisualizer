//! Reads tables of SQLite 3 files, such as the `.db3` files of ROS 2 recordings. No SQL, no indices, no writing.
//!
//! Follows <https://www.sqlite.org/fileformat2.html>. The bytes are untrusted: whatever does not fit is `None` or
//! skipped.

use std::borrow::Cow;

pub(crate) const MAGIC: &[u8] = b"SQLite format 3\0";
/// Trees of real files are at most a handful of levels deep.
const MAX_DEPTH: usize = 24;

pub(crate) struct Db<'a> {
    bytes: &'a [u8],
    page: usize,
    /// Bytes of a page that hold data.
    usable: usize,
}

/// A column value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Value<'a> {
    Null,
    Int(i64),
    Real(f64),
    /// Text or blob.
    Bytes(&'a [u8]),
}

impl<'a> Value<'a> {
    pub fn int(self) -> Option<i64> {
        if let Self::Int(i) = self { Some(i) } else { None }
    }
    pub fn bytes(self) -> Option<&'a [u8]> {
        if let Self::Bytes(b) = self { Some(b) } else { None }
    }
    pub fn text(self) -> Option<&'a str> {
        std::str::from_utf8(self.bytes()?).ok()
    }
}

pub(crate) struct Table {
    root: u32,
    pub columns: Vec<String>,
}

impl Table {
    pub fn column(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|c| c.eq_ignore_ascii_case(name))
    }
}

fn be16(b: &[u8], at: usize) -> Option<usize> {
    Some(usize::from(u16::from_be_bytes(b.get(at..at + 2)?.try_into().ok()?)))
}

fn be32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn varint(b: &[u8], at: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    for i in 0..9 {
        let x = *b.get(*at)?;
        *at += 1;
        if i == 8 {
            return Some(v << 8 | u64::from(x));
        }
        v = v << 7 | u64::from(x & 0x7f);
        if x < 0x80 {
            break;
        }
    }
    Some(v)
}

/// The columns of a record.
pub(crate) fn values(record: &[u8]) -> Option<Vec<Value<'_>>> {
    let mut at = 0;
    let mut data = usize::try_from(varint(record, &mut at)?).ok()?;
    let head = record.get(..data)?;
    let mut out = Vec::new();
    while at < head.len() {
        let kind = varint(head, &mut at)?;
        let len = match kind {
            0 | 8 | 9 => 0,
            1..=4 => kind as usize,
            5 => 6,
            6 | 7 => 8,
            10 | 11 => return None,
            n => usize::try_from((n - 12) / 2).ok()?,
        };
        let b = record.get(data..data.checked_add(len)?)?;
        data += len;
        out.push(match kind {
            0 => Value::Null,
            8 => Value::Int(0),
            9 => Value::Int(1),
            7 => Value::Real(f64::from_be_bytes(b.try_into().ok()?)),
            1..=6 => {
                let negative = b[0] & 0x80 != 0;
                Value::Int(b.iter().fold(if negative { -1 } else { 0 }, |v, &x| v << 8 | i64::from(x)))
            }
            _ => Value::Bytes(b),
        });
    }
    Some(out)
}

/// Column names of a `CREATE TABLE` statement.
fn columns(sql: &str) -> Option<Vec<String>> {
    let body = &sql[sql.find('(')? + 1..sql.rfind(')')?];
    let (mut depth, mut start, mut parts) = (0, 0, Vec::new());
    for (i, c) in body.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(&body[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(&body[start..]);
    let name = |p: &str| p.split_whitespace().next().map(|n| n.trim_matches(['"', '`', '[', ']', '\'']).to_string());
    let constraint =
        |n: &String| ["primary", "foreign", "unique", "check", "constraint"].contains(&n.to_ascii_lowercase().as_str());
    Some(parts.into_iter().filter_map(name).filter(|n| !constraint(n)).collect())
}

impl<'a> Db<'a> {
    pub fn open(bytes: &'a [u8]) -> Result<Self, String> {
        let head = bytes.get(..100).filter(|h| h.starts_with(MAGIC)).ok_or("not an SQLite 3 file")?;
        let page = match be16(head, 16) {
            Some(1) => 65536,
            Some(n) if n >= 512 && n.is_power_of_two() => n,
            _ => return Err("the SQLite page size is invalid".into()),
        };
        let usable = page - usize::from(head[20]);
        if usable < 480 {
            return Err("the SQLite page size is invalid".into());
        }
        if be32(head, 56).is_some_and(|e| e > 1) {
            return Err("SQLite files with UTF-16 text are not supported".into());
        }
        Ok(Self { bytes, page, usable })
    }

    /// Whether the file is shorter than it says it is.
    pub fn cut_short(&self) -> bool {
        be32(self.bytes, 28).is_some_and(|n| n as usize > self.bytes.len() / self.page)
    }

    /// The page and where its b-tree header starts.
    fn page(&self, n: u32) -> Option<(&'a [u8], usize)> {
        let start = (n as usize).checked_sub(1)?.checked_mul(self.page)?;
        let p = self.bytes.get(start..start.checked_add(self.page)?)?;
        Some((&p[..self.usable], if n == 1 { 100 } else { 0 }))
    }

    /// The table with this name, from the schema.
    pub fn table(&self, name: &str) -> Option<Table> {
        let mut found = None;
        for leaf in self.leaves(1) {
            self.rows(leaf, |_, record| {
                let Some(v) = values(record) else { return };
                if let [kind, _, table, root, sql, ..] = v[..]
                    && kind.text() == Some("table")
                    && table.text().is_some_and(|t| t.eq_ignore_ascii_case(name))
                    && let Some(root) = root.int().and_then(|r| u32::try_from(r).ok())
                    && let Some(columns) = sql.text().and_then(columns)
                {
                    found = Some(Table { root, columns });
                }
            });
        }
        found
    }

    /// The pages that hold the rows of a table, in row order.
    pub fn table_leaves(&self, table: &Table) -> Vec<u32> {
        self.leaves(table.root)
    }

    fn leaves(&self, root: u32) -> Vec<u32> {
        let mut out = Vec::new();
        // A damaged tree can point back into itself; a page is good for one visit.
        let mut seen = vec![false; self.bytes.len() / self.page + 1];
        let mut stack = vec![(root, 0)];
        while let Some((n, depth)) = stack.pop() {
            let Some((p, h)) = self.page(n) else { continue };
            if depth > MAX_DEPTH || std::mem::replace(&mut seen[n as usize], true) {
                continue;
            }
            match p[h] {
                0x0d => out.push(n),
                0x05 => {
                    let below = |at: usize| be32(p, at).map(|c| (c, depth + 1));
                    // Last first, as the stack turns them round.
                    stack.extend(below(h + 8));
                    let cells = be16(p, h + 3).unwrap_or(0);
                    stack.extend((0..cells).rev().filter_map(|i| below(be16(p, h + 12 + 2 * i)?)));
                }
                _ => {}
            }
        }
        out
    }

    /// Call `f` with the id and the record of every row on a leaf page. Returns how many rows could not be read.
    pub fn rows(&self, leaf: u32, mut f: impl FnMut(i64, &[u8])) -> usize {
        let Some((p, h)) = self.page(leaf) else { return 1 };
        let mut bad = 0;
        for i in 0..be16(p, h + 3).unwrap_or(0) {
            match be16(p, h + 8 + 2 * i).and_then(|at| self.row(p, at)) {
                Some((id, record)) => f(id, &record),
                None => bad += 1,
            }
        }
        bad
    }

    fn row(&self, p: &'a [u8], mut at: usize) -> Option<(i64, Cow<'a, [u8]>)> {
        let len = usize::try_from(varint(p, &mut at)?).ok()?;
        let id = varint(p, &mut at)? as i64;
        let u = self.usable;
        if len <= u - 35 {
            return Some((id, p.get(at..at + len)?.into()));
        }
        if len > self.bytes.len() {
            return None;
        }
        // A long record keeps its start here and the rest in a chain of pages.
        let least = (u - 12) * 32 / 255 - 23;
        let local = least + (len - least) % (u - 4);
        let local = if local <= u - 35 { local } else { least };
        let mut out = Vec::with_capacity(len);
        out.extend_from_slice(p.get(at..at + local)?);
        let mut next = be32(p, at + local)?;
        while out.len() < len {
            // Every page adds bytes, so a chain that runs in a circle ends as well.
            let start = (next as usize).checked_sub(1)?.checked_mul(self.page)?;
            let page = self.bytes.get(start..start.checked_add(self.page)?)?;
            let n = (len - out.len()).min(u - 4);
            out.extend_from_slice(&page[4..4 + n]);
            next = be32(page, 0)?;
        }
        Some((id, out.into()))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const PAGE: usize = 512;

    fn put_varint(out: &mut Vec<u8>, v: usize) {
        let mut groups = vec![(v & 0x7f) as u8];
        let mut v = v >> 7;
        while v > 0 {
            groups.push((v & 0x7f) as u8 | 0x80);
            v >>= 7;
        }
        out.extend(groups.iter().rev());
    }

    fn record(values: &[Value]) -> Vec<u8> {
        let (mut head, mut data) = (Vec::new(), Vec::new());
        for v in values {
            match *v {
                Value::Null => head.push(0),
                Value::Int(i) => {
                    head.push(6);
                    data.extend(i.to_be_bytes());
                }
                Value::Real(r) => {
                    head.push(7);
                    data.extend(r.to_be_bytes());
                }
                Value::Bytes(b) => {
                    put_varint(&mut head, b.len() * 2 + 12);
                    data.extend(b);
                }
            }
        }
        let mut out = vec![head.len() as u8 + 1];
        assert!(out[0] < 128);
        out.extend(head);
        out.extend(data);
        out
    }

    /// A database of the tables `(sql, rows)`, one row to a page so that every table is a tree with overflow chains.
    pub(crate) fn database(tables: &[(&str, &str, Vec<Vec<Value>>)]) -> Vec<u8> {
        fn leaf(pages: &mut Vec<Vec<u8>>, at: usize, h: usize, rows: &[(usize, Vec<u8>)]) {
            let mut end = PAGE;
            for (i, (id, r)) in rows.iter().enumerate() {
                let mut cell = Vec::new();
                put_varint(&mut cell, r.len());
                put_varint(&mut cell, *id);
                if r.len() <= PAGE - 35 {
                    cell.extend(r);
                } else {
                    let least = (PAGE - 12) * 32 / 255 - 23;
                    let local = least + (r.len() - least) % (PAGE - 4);
                    let local = if local <= PAGE - 35 { local } else { least };
                    cell.extend(&r[..local]);
                    cell.extend((pages.len() as u32 + 1).to_be_bytes());
                    let parts: Vec<_> = r[local..].chunks(PAGE - 4).collect();
                    for (k, part) in parts.iter().enumerate() {
                        let next = if k + 1 < parts.len() { pages.len() as u32 + 2 } else { 0 };
                        let mut page = [&next.to_be_bytes()[..], part].concat();
                        page.resize(PAGE, 0);
                        pages.push(page);
                    }
                }
                end -= cell.len();
                pages[at][end..end + cell.len()].copy_from_slice(&cell);
                pages[at][h + 8 + 2 * i..][..2].copy_from_slice(&(end as u16).to_be_bytes());
            }
            pages[at][h] = 0x0d;
            pages[at][h + 3..h + 5].copy_from_slice(&(rows.len() as u16).to_be_bytes());
        }
        let mut pages = vec![vec![0; PAGE]];
        pages[0][..16].copy_from_slice(MAGIC);
        pages[0][16..18].copy_from_slice(&(PAGE as u16).to_be_bytes());
        pages[0][56..60].copy_from_slice(&1u32.to_be_bytes());
        let mut schema = Vec::new();
        for (i, (name, sql, rows)) in tables.iter().enumerate() {
            let root = pages.len();
            pages.push(vec![0; PAGE]);
            let mut children = Vec::new();
            for (k, row) in rows.iter().enumerate() {
                children.push(pages.len() as u32 + 1);
                pages.push(vec![0; PAGE]);
                leaf(&mut pages, children[k] as usize - 1, 0, &[(k + 1, record(row))]);
            }
            let (last, before) = children.split_last().unwrap();
            pages[root][0] = 0x05;
            pages[root][3..5].copy_from_slice(&(before.len() as u16).to_be_bytes());
            pages[root][8..12].copy_from_slice(&last.to_be_bytes());
            for (k, c) in before.iter().enumerate() {
                let at = PAGE - 8 * (k + 1);
                pages[root][at..at + 4].copy_from_slice(&c.to_be_bytes());
                pages[root][at + 4] = k as u8 + 1;
                pages[root][12 + 2 * k..][..2].copy_from_slice(&(at as u16).to_be_bytes());
            }
            let text = |s: &'static [u8]| Value::Bytes(s);
            let name = Value::Bytes(name.as_bytes());
            let row = [text(b"table"), name, name, Value::Int(root as i64 + 1), Value::Bytes(sql.as_bytes())];
            schema.push((i + 1, record(&row)));
        }
        leaf(&mut pages, 0, 100, &schema);
        pages.concat()
    }

    #[test]
    fn reads_rows_with_and_without_overflow() {
        let long: Vec<u8> = (0..3000u32).map(|i| (i % 251) as u8).collect();
        let rows: Vec<Vec<Value>> = [0, 5, 470, 480, 512, 3000]
            .iter()
            .map(|&n| vec![Value::Null, Value::Int(-7 - n as i64), Value::Real(0.5), Value::Bytes(&long[..n])])
            .collect();
        let sql =
            "CREATE TABLE t(id INTEGER PRIMARY KEY, \"n\" INT, r REAL CHECK(max(r, 1) > 0), b BLOB, UNIQUE (n, r))";
        let file = database(&[("t", sql, rows.clone())]);
        let db = Db::open(&file).unwrap();
        assert!(db.table("u").is_none());
        let t = db.table("T").unwrap();
        assert_eq!(t.columns, ["id", "n", "r", "b"]);
        let mut got = 0;
        for leaf in db.table_leaves(&t) {
            let bad = db.rows(leaf, |id, r| {
                assert_eq!((id as usize, values(r).unwrap()), (got + 1, rows[got].clone()));
                got += 1;
            });
            assert_eq!(bad, 0);
        }
        assert_eq!(got, rows.len());
    }

    #[test]
    fn numbers_of_every_width() {
        // Header: 7 bytes, then 1, 2, 3, 6 byte integers, and the constants 0 and 1.
        let r = [7, 1, 2, 3, 5, 8, 9, 0xff, 0x01, 0x00, 0xff, 0xff, 0xfe, 0, 0, 0, 0, 1, 0];
        let ints: Vec<_> = values(&r).unwrap().into_iter().map(|v| v.int().unwrap()).collect();
        assert_eq!(ints, [-1, 256, -2, 256, 0, 1]);
        assert!(values(&r[..12]).is_none(), "cut short");
        let mut at = 0;
        assert_eq!((varint(&[0xff; 9], &mut at), at), (Some(u64::MAX), 9));
    }
}
