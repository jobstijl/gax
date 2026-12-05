//! The colours of light for the optics ports: CIE 1931's colour matching functions as
//! `gax_colour`'s XYZ, and white light as the sum of its wavelengths' lights.

use gax_colour::ops::{Map, colour_map};
use gax_colour::{Light, LinearRgb, Oklab, Xyz};

/// The CIE 1931 colour matching functions at a wavelength in nm, by the multi-lobe fit of
/// Wyman, Sloan and Shirley (2013): `x̄, ȳ, z̄`.
pub fn matching(wavelength: f64) -> [f64; 3] {
    let lobe = |centre: f64, below: f64, above: f64| {
        let width = if wavelength < centre { below } else { above };
        (-0.5 * ((wavelength - centre) / width).powi(2)).exp()
    };
    [
        1.056 * lobe(599.8, 37.9, 31.0) + 0.362 * lobe(442.0, 16.0, 26.7)
            - 0.065 * lobe(501.1, 20.4, 26.2),
        0.821 * lobe(568.8, 46.9, 40.5) + 0.286 * lobe(530.9, 16.3, 31.1),
        1.217 * lobe(437.0, 11.8, 36.0) + 0.681 * lobe(459.0, 26.0, 13.8),
    ]
}

/// Light of tristimulus values `xyz` (luminance at most one), within the display's gamut
/// at its luminance.
pub fn of_xyz([x, y, z]: [f64; 3]) -> Light {
    let xyz = Xyz::new(x as f32, y as f32, z as f32, 1.0);
    xyz.convert::<gax_colour::space::LinearRgb>().to_gamut()
}

/// The hue of a wavelength at one perceived lightness: its colour in Oklab at lightness
/// `lightness`, brought into the gamut.
pub fn hue(wavelength: f64, lightness: f32) -> Light {
    let [x, y, z] = matching(wavelength);
    let xyz = Xyz::new(x as f32, y as f32, z as f32, 1.0);
    let even: Oklab = xyz
        .convert::<gax_colour::space::Oklab>()
        .with_lightness(lightness);
    let light: LinearRgb = even.convert();
    light.to_gamut()
}

/// White light of equal power at each of a list of wavelengths: each wavelength's light, a
/// point of linear sRGB whose weight is its share of the whole, balanced so that all of them
/// together are the display's white at weight one.
#[derive(Clone, Debug)]
pub struct White {
    parts: Vec<(f64, Light)>,
}

impl White {
    /// White light of the given wavelengths in nm.
    pub fn new(wavelengths: impl IntoIterator<Item = f64>) -> White {
        let wavelengths: Vec<f64> = wavelengths.into_iter().collect();
        let share = (wavelengths.len() as f32).recip();
        let unbalanced: Vec<Light> = wavelengths
            .iter()
            .map(|w| {
                let [x, y, z] = matching(*w).map(|v| v as f32);
                // The colour matching functions are radiance per unit of power: the point's
                // coordinates as they stand, at the wavelength's share of the weight.
                let xyz = Xyz::from_point(gax::pga3d::Point::new(x, y, z, share));
                xyz.convert::<gax_colour::space::LinearRgb>()
            })
            .collect();
        // The balance: each coordinate of linear sRGB over the whole's, a map of colour
        // points that takes the sum of the parts to white.
        let [r, g, b, _] = unbalanced
            .iter()
            .fold(gax_colour::light::DARK, |sum, l| sum + *l)
            .to_premultiplied()
            .map(f64::from);
        let balance: Map = colour_map([
            [r.recip(), 0.0, 0.0],
            [0.0, g.recip(), 0.0],
            [0.0, 0.0, b.recip()],
        ]);
        let balanced = unbalanced
            .into_iter()
            .map(|l| LinearRgb::from_point(balance.of(l.point())));
        White {
            parts: wavelengths.into_iter().zip(balanced).collect(),
        }
    }

    /// The wavelengths, in nm.
    pub fn wavelengths(&self) -> impl ExactSizeIterator<Item = f64> + '_ {
        self.parts.iter().map(|(w, _)| *w)
    }

    /// The light left of the white when the share `passed(wavelength)` of each wavelength
    /// passes: the sum of the wavelengths' lights, each faded to its share. Its coordinates are
    /// linear radiance, one for white passing whole.
    pub fn through(&self, passed: impl Fn(f64) -> f64) -> Light {
        self.parts
            .iter()
            .fold(gax_colour::light::DARK, |sum, (w, l)| {
                sum + l.faded(passed(*w) as f32)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::White;

    /// Light passing whole is the display's white, and half of every wavelength is half of it.
    #[test]
    fn white_light_passing_whole_is_white() {
        let white = White::new((0..31).map(|k| 400.0 + 10.0 * f64::from(k)));
        for share in [1.0, 0.5] {
            let seen = white.through(|_| share).to_premultiplied();
            for v in seen {
                assert!((v - share as f32).abs() < 1e-5, "{seen:?}");
            }
        }
    }
}
