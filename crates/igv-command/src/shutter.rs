//! Motion blur and rolling shutter for exported frames: the average of pictures taken while the shutter is open.

use igv_scene::Image;
use rayon::prelude::*;

/// How a camera exposes one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shutter {
    /// Seconds each row gathers light.
    pub exposure: f64,
    /// Seconds between the start of the first row and that of the last; 0 exposes all rows at once.
    pub readout: f64,
    /// Pictures taken per frame.
    pub samples: usize,
}

impl Shutter {
    pub fn new(exposure: f64, readout: f64, samples: usize) -> Result<Self, String> {
        if !(exposure.is_finite() && readout.is_finite() && exposure >= 0.0 && readout >= 0.0) {
            return Err("shutter times must be 0 or more seconds".into());
        }
        if !(1..=1024).contains(&samples) {
            return Err("shutter samples must be between 1 and 1024".into());
        }
        Ok(Self { exposure, readout, samples })
    }

    /// Seconds after the start of the frame at which picture `i` is taken.
    pub fn time(&self, i: usize) -> f64 {
        (self.exposure + self.readout) * (i as f64 + 0.5) / self.samples as f64
    }

    /// Share of picture `i` in the row at height `y`, 0 at the top to 1 at the bottom.
    fn weight(&self, i: usize, y: f64) -> f64 {
        let step = (self.exposure + self.readout) / self.samples as f64;
        if step <= 0.0 {
            return 1.0;
        }
        // The stretch of time the picture stands for, against the time the row is exposed; an instant still has some
        // width, so that no row goes without.
        let width = self.exposure.max(step * 1e-6);
        let open = (self.exposure + self.readout - width) * y;
        let close = open + width;
        let from = step * i as f64;
        ((from + step).min(close) - from.max(open)).max(0.0)
    }
}

/// Adds pictures up in linear light, as a sensor does.
pub struct Exposure {
    shutter: Shutter,
    width: usize,
    height: usize,
    sum: Vec<[f32; 4]>,
    linear: Vec<f32>,
}

impl Exposure {
    pub fn new(shutter: Shutter, width: u32, height: u32) -> Self {
        let linear = (0..256).map(|v| igv_scene::srgb_to_linear(f64::from(v) / 255.0) as f32).collect();
        let (width, height) = (width as usize, height as usize);
        Self { shutter, width, height, sum: vec![[0.0; 4]; width * height], linear }
    }

    /// Add picture `i`, taken at [`Shutter::time`].
    pub fn add(&mut self, i: usize, img: &Image) {
        assert_eq!((img.width as usize, img.height as usize), (self.width, self.height), "pictures of one size");
        let (w, last, shutter, linear) = (self.width, (self.height.max(2) - 1) as f64, self.shutter, &self.linear);
        self.sum.par_chunks_mut(w).zip(img.rgba8.par_chunks(w * 4)).enumerate().for_each(|(y, (sum, row))| {
            let share = shutter.weight(i, y as f64 / last) as f32;
            if share > 0.0 {
                for (s, p) in sum.iter_mut().zip(row.as_chunks::<4>().0) {
                    // Colour counts by its opacity.
                    let a = share * f32::from(p[3]) / 255.0;
                    (0..3).for_each(|k| s[k] += linear[usize::from(p[k])] * a);
                    s[3] += a;
                }
            }
        });
    }

    /// The finished frame.
    pub fn develop(self) -> Image {
        let mut img = Image::new(self.width as u32, self.height as u32);
        let (last, shutter) = ((self.height.max(2) - 1) as f64, self.shutter);
        img.rgba8.par_chunks_mut(self.width * 4).zip(self.sum.par_chunks(self.width)).enumerate().for_each(
            |(y, (row, sum))| {
                let total: f64 = (0..shutter.samples).map(|i| shutter.weight(i, y as f64 / last)).sum();
                for (p, s) in row.as_chunks_mut::<4>().0.iter_mut().zip(sum) {
                    let encode = |v: f32| {
                        let v = v.clamp(0.0, 1.0);
                        if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
                    };
                    let byte = |v: f32| (v * 255.0 + 0.5) as u8;
                    (0..3).for_each(|k| p[k] = byte(encode(s[k] / s[3].max(1e-9))));
                    p[3] = byte((s[3] / total as f32).min(1.0));
                }
            },
        );
        img
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A white bar one pixel wide that moves a pixel per picture.
    fn film(shutter: Shutter) -> Image {
        let mut e = Exposure::new(shutter, 8, 5);
        for i in 0..shutter.samples {
            let mut img = Image::new(8, 5);
            for (k, p) in img.rgba8.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *p = if k % 8 == i { [255; 4] } else { [0, 0, 0, 255] };
            }
            e.add(i, &img);
        }
        e.develop()
    }

    #[test]
    fn exposure_blurs_and_readout_slants() {
        let row = |img: &Image, y: usize| -> Vec<u8> { (0..8).map(|x| img.rgba8[(y * 8 + x) * 4]).collect() };
        // All rows alike, the light spread evenly: a quarter of white is 137 in sRGB.
        let blur = film(Shutter::new(0.01, 0.0, 4).unwrap());
        for y in 0..5 {
            assert_eq!(row(&blur, y), [137, 137, 137, 137, 0, 0, 0, 0]);
        }
        // No exposure to speak of: each row sees one moment, later rows a later one.
        let slant = film(Shutter::new(0.0, 0.016, 8).unwrap());
        assert_eq!(row(&slant, 0), [255, 0, 0, 0, 0, 0, 0, 0]);
        // Half way down falls between two pictures: half of each, 188 in sRGB.
        assert_eq!(row(&slant, 2), [0, 0, 0, 188, 188, 0, 0, 0]);
        assert_eq!(row(&slant, 4), [0, 0, 0, 0, 0, 0, 0, 255]);
        assert!(slant.rgba8.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        // One picture comes back as it was.
        assert_eq!(row(&film(Shutter::new(0.0, 0.0, 1).unwrap()), 3), [255, 0, 0, 0, 0, 0, 0, 0]);
        assert!(Shutter::new(-1.0, 0.0, 4).is_err() && Shutter::new(0.0, 0.0, 0).is_err());
    }
}
