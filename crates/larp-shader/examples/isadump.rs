// (local scratch) isadump FILE.cdxil [full]: the console GFX10 program(s) in a saved shader container,
// as instruction names with counts (and every instruction in order with `full`).
use larp_shader::{Container, FourCC};
use std::collections::BTreeMap;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("FILE.cdxil");
    let full = args.next().as_deref() == Some("full");
    let bytes = std::fs::read(&path).expect("read");
    let c = Container::parse(&bytes).expect("container");
    let part = c.part(FourCC::DXIL).expect("DXIL part");
    let programs = larp_shader::native::native_programs(part.data).expect("native programs");
    for p in programs {
        println!("== stage {:?} wave64 {} vgprs {} code {} bytes", p.stage, p.wave64, p.vgprs, p.code.len());
        let insts = match larp_shader::gfx10::decode(&p.code) {
            Ok(i) => i,
            Err(e) => {
                println!("decode failed: {e:?}");
                continue;
            }
        };
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for i in &insts {
            let name = i.name().unwrap_or("?");
            *counts.entry(name).or_default() += 1;
            if full {
                let words: Vec<String> = i.words.iter().map(|w| format!("{w:08x}")).collect();
                println!("{:6x}: {:32} {}", i.offset, name, words.join(" "));
            }
        }
        for (name, n) in counts {
            println!("{n:5} {name}");
        }
    }
}
