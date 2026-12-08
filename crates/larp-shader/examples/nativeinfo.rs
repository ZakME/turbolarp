// scratch: console program facts for chosen containers
use larp_shader::{Container, FourCC, HwStage, native::StageIo};
fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap();
    let only: Vec<String> = args.collect();
    let bytes = std::fs::read(&path).unwrap();
    let mut at = 8;
    while at + 4 <= bytes.len() {
        let len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        if at + 4 + len > bytes.len() {
            break;
        }
        let c = &bytes[at + 4..at + 4 + len];
        at += 4 + len;
        let id = blake3::hash(c).to_hex()[..16].to_owned();
        if !only.contains(&id) {
            continue;
        }
        let k = Container::parse(c).unwrap();
        let d = k.part(FourCC::DXIL).unwrap();
        for p in larp_shader::native_programs(d.data).unwrap() {
            if !matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            ) {
                continue;
            }
            let ins = larp_shader::gfx10::decode(&p.code).unwrap();
            let mut s = 0;
            let mut v = 0;
            let mut smem = 0;
            let mut vmem = 0;
            let mut lds = 0;
            let mut tex = 0;
            let mut br = 0;
            for i in &ins {
                let n = i.name().unwrap_or("?");
                if n.starts_with("s_load") || n.starts_with("s_buffer_load") {
                    smem += 1
                } else if n.starts_with("s_cbranch") || n.starts_with("s_branch") {
                    br += 1
                } else if n.starts_with("s_") {
                    s += 1
                } else if n.starts_with("ds_") {
                    lds += 1
                } else if n.starts_with("image_") {
                    tex += 1
                } else if n.starts_with("buffer_")
                    || n.starts_with("tbuffer_")
                    || n.starts_with("global_")
                {
                    vmem += 1
                } else {
                    v += 1
                }
            }
            let thr = match &p.io {
                StageIo::Cs(cs) => format!("{:?}", cs.threads),
                _ => String::new(),
            };
            println!(
                "{id} {:?} wave64={} vgprs={} threads={thr} insts={} valu={v} salu={s} smem={smem} vmem={vmem} image={tex} lds={lds} branches={br}",
                p.stage,
                p.wave64,
                p.vgprs,
                ins.len()
            );
        }
    }
}
