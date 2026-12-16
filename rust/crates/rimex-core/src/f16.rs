//! Exact IEEE-754 binary16 (f16) to f32 conversion with cached 64K LUT.

use std::sync::OnceLock;

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16 -> normalized f32
            let mut m = mant;
            let mut e: u32 = 127 - 15 + 1;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        // Inf or NaN
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        // Normal f16
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };

    f32::from_bits(out_bits)
}

static F16_LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();

#[inline]
pub fn f16_lut() -> &'static [f32; 65536] {
    F16_LUT.get_or_init(|| {
        let mut table = Box::new([0.0f32; 65536]);
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = f16_to_f32(i as u16);
        }
        table
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16_special_and_normal_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert_eq!(f16_to_f32(0x3555) > 0.333 && f16_to_f32(0x3555) < 0.334, true);
        // Subnormal smallest positive f16 = 2^-24
        let smallest = f16_to_f32(0x0001);
        assert!((smallest - (2.0f32).powi(-24)).abs() < 1e-12);
        // LUT matches scalar
        let lut = f16_lut();
        assert_eq!(lut[0x3C00], 1.0);
        assert_eq!(lut[0x0001], smallest);
    }
}
