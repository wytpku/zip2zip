//! ID-only benchmark bridge for the fixed Phi tokenizer. The BPE kernels are
//! supplied by mtc-inc-bpe. Python verifies both tokenizer files before setup.
use std::ptr;
use std::slice;
use std::str;

use mtc_inc_bpe::{Dictionary, IncBpeTokenizer, NormalizedDict, TokenId, Vocab, bpe_with_heap};

struct Added {
    content: String,
    id: TokenId,
    rstrip: bool,
}

pub struct Engine {
    tokenizer: IncBpeTokenizer,
    added: Vec<Added>,
    ascii: [TokenId; 128],
    bytes: [TokenId; 256],
    space: TokenId,
}

impl Engine {
    fn create(pieces: &[u8], rules: &[[u32; 2]], added: &[[u32; 2]]) -> Result<Self, String> {
        let words = pieces.split(|b| *b == 0).map(<[u8]>::to_vec);
        let vocab = Vocab::new(words).map_err(|e| e.to_string())?;
        let mut added_words = Vec::with_capacity(added.len());
        for &[id, rstrip] in added {
            let content = vocab.get_token(id).ok_or("added token is missing")?;
            added_words.push(Added {
                content: str::from_utf8(content).map_err(|e| e.to_string())?.to_owned(),
                id: TokenId::new(id),
                rstrip: rstrip != 0,
            });
        }
        added_words.sort_by_key(|word| std::cmp::Reverse(word.content.len()));
        let mut bytes = [TokenId::MAX; 256];
        for (i, id) in bytes.iter_mut().enumerate() {
            *id = vocab.find_token_id(format!("<0x{i:02X}>")).ok_or("missing fallback byte")?;
        }
        let space = vocab.find_by_char('▁').ok_or("missing metaspace")?;
        let ascii = std::array::from_fn(|i| match i as u8 {
            b' ' => space,
            b => vocab.find_by_char(char::from(b)).unwrap_or(bytes[i]),
        });
        let dict = Dictionary::new_from_id_pair(vocab, rules.iter().map(|&[l, r]| (l, r)))
            .map_err(|e| e.to_string())?;
        // A Phi atomic piece is a single Unicode scalar. Hugging Face fallback
        // byte IDs and added IDs participate in no rules and pass through feed().
        let normalized = NormalizedDict::new_in_utf8(dict).map_err(|e| e.to_string())?;
        Ok(Self {
            tokenizer: IncBpeTokenizer::new(normalized),
            added: added_words, ascii, bytes, space,
        })
    }

    fn ordinary_atoms(&self, text: &str, atoms: &mut Vec<TokenId>) {
        if text.is_empty() {
            return;
        }
        atoms.push(self.space);
        for c in text.chars() {
            if c.is_ascii() {
                atoms.push(self.ascii[c as usize]);
            } else if let Some(id) = self.tokenizer.find_by_char(c) {
                atoms.push(id);
            } else {
                let mut utf8 = [0u8; 4];
                atoms.extend(c.encode_utf8(&mut utf8).bytes().map(|b| self.bytes[b as usize]));
            }
        }
    }

    fn atoms(&self, text: &str) -> Vec<TokenId> {
        let mut atoms = Vec::with_capacity(text.len() + 1);
        let mut start = 0;
        let mut scan = 0;
        // Every added token in the pinned file begins with '<'. Ordinary
        // substrings on either side are normalized independently, as in HF.
        while let Some(offset) = text[scan..].find('<') {
            let at = scan + offset;
            let rest = &text[at..];
            if let Some(token) = self.added.iter().find(|t| rest.starts_with(&t.content)) {
                self.ordinary_atoms(&text[start..at], &mut atoms);
                atoms.push(token.id);
                start = at + token.content.len();
                if token.rstrip {
                    start = text.len() - text[start..].trim_start().len();
                }
                scan = start;
            } else {
                scan = at + 1;
            }
        }
        self.ordinary_atoms(&text[start..], &mut atoms);
        atoms
    }

    fn encode_atoms(&self, atoms: Vec<TokenId>, heap: bool, out: &mut [u32]) -> isize {
        // Every merge consumes two atoms. A buffer with one slot per atom
        // is sufficient even if none of them merge.
        if out.len() < atoms.len() {
            return -1;
        }
        if heap {
            let ids = bpe_with_heap::<false>(&self.tokenizer, atoms);
            for (&id, dest) in ids.iter().zip(out.iter_mut()) {
                *dest = id.inner();
            }
            ids.len() as isize
        } else {
            let state = self.tokenizer.tokenize(atoms);
            let mut count = 0;
            for id in state.current_token_chain().token_ids() {
                out[count] = id.inner();
                count += 1;
            }
            out[..count].reverse();
            count as isize
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn phi_create(
    pieces: *const u8, nbytes: usize,
    rules: *const [u32; 2], nrules: usize,
    added: *const [u32; 2], nadded: usize,
) -> *mut Engine {
    let result = unsafe { Engine::create(
        slice::from_raw_parts(pieces, nbytes), slice::from_raw_parts(rules, nrules),
        slice::from_raw_parts(added, nadded),
    ) };
    match result {
        Ok(engine) => Box::into_raw(Box::new(engine)),
        Err(error) => { eprintln!("Phi BPE setup: {error}"); ptr::null_mut() }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn phi_free(engine: *mut Engine) {
    if !engine.is_null() {
        drop(unsafe { Box::from_raw(engine) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn phi_merge(
    engine: &Engine, atoms: *const u32, len: usize, heap: bool, out: *mut u32, capacity: usize,
) -> isize {
    let atoms = unsafe { slice::from_raw_parts(atoms, len) };
    let output = unsafe { slice::from_raw_parts_mut(out, capacity) };
    engine.encode_atoms(atoms.iter().copied().map(TokenId::new).collect(), heap, output)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn phi_encode(
    engine: &Engine, input: *const u8, len: usize, heap: bool, out: *mut u32, capacity: usize,
) -> isize {
    let raw = unsafe { slice::from_raw_parts(input, len) };
    let Ok(text) = str::from_utf8(raw) else { return -1; };
    let output = unsafe { slice::from_raw_parts_mut(out, capacity) };
    engine.encode_atoms(engine.atoms(text), heap, output)
}
