//! Scene IR schema semantic version and canonical SHA-256 schema hash.

use alloc::string::String;
use core::fmt;

use crate::hash::Sha256;

/// Semantic version of the `aprender-scene-ir` v2 schema (`contracts/visual-theme-v1.yaml`).
pub const SCENE_IR_SEMVER: &str = "2.0.0";

/// Canonical Scene IR v2 schema descriptor hashed into [`SceneIrVersion::schema_hash`].
pub const SCENE_IR_SCHEMA_SPEC: &str = "\
APR-SCENE-IR-SCHEMA-V2\n\
PacketHeader:frame_index:u64,pts_90k:u64,width:u32,height:u32,kind:SceneKind,state_hash:[u8;32],fps:Rational,seed:u64,sim_sha:[u8;32],scene_sha:[u8;32],scene_ir_version:SceneIrVersion\n\
CameraRig:eye:[f32;3],target:[f32;3],up:[f32;3],fov_y_rad:f32,near:f32,far:f32,zoom:f32,max_coord:65536\n\
LightingRigId:u16\n\
AssetDigestEntry:kind:AssetKind,id:u32,glb_sha256:[u8;32]\n\
Instance3d:mesh_id:u32,material_id:u32,transform:[f32;16],base_color:RgbaLinear,metallic:f32,roughness:f32\n\
Light:kind:LightKind,position:[f32;3],direction:[f32;3],color:RgbaLinear,intensity:f32\n\
Instance2d:rect:Rect2d,shape:Shape2d,color:RgbaLinear,z_order:i16\n\
PathOp:MoveTo(f32,f32)|LineTo(f32,f32)|QuadTo(f32,f32,f32,f32)|Close\n\
PathBatch:start_op:u32,op_count:u32,stroke_px:f32,stroke_color:RgbaLinear,fill_color:Option<RgbaLinear>\n\
TextRun:x:f32,y:f32,size_px:f32,color:RgbaLinear,monospace:bool,text_offset:u32,text_len:u32\n\
TextBox:Rect2d\n\
HudItem:rect:Rect2d,bg_color:RgbaLinear,border_color:RgbaLinear,border_px:f32,label_run:Option<u32>\n\
EventTape:Vec<(u64,TapeEvent)>\n\
TapeEvent:ParamSet(u16,f64)|PointerImpulse(f32,f32)|ScenarioSwitch(u16)\n";

/// Scene IR schema identity pairing its semantic version with its SHA-256 schema hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SceneIrVersion {
    /// Semantic version of the Scene IR schema.
    pub semver: &'static str,
    /// Canonical 32-byte SHA-256 digest of the schema descriptor.
    pub schema_hash: [u8; 32],
}

impl SceneIrVersion {
    /// Compute a [`SceneIrVersion`] from a semver string and canonical schema specification.
    pub fn compute(semver: &'static str, schema_spec: &str) -> Self {
        let mut h = Sha256::new();
        h.update(b"APR-SCENE-IR-VERSION\0");
        h.update(semver.as_bytes());
        h.update(b"\0");
        h.update(schema_spec.as_bytes());
        Self {
            semver,
            schema_hash: h.finalize(),
        }
    }

    /// Format [`Self::schema_hash`] as 64 lowercase hexadecimal characters.
    pub fn schema_hash_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for b in self.schema_hash {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }
}

impl fmt::Display for SceneIrVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}+{}", self.semver, self.schema_hash_hex())
    }
}

/// Return the active Scene IR semantic version and deterministic SHA-256 schema hash.
pub fn scene_ir_version() -> SceneIrVersion {
    SceneIrVersion::compute(SCENE_IR_SEMVER, SCENE_IR_SCHEMA_SPEC)
}
