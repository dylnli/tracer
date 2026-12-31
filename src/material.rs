use std::{f32::consts::FRAC_1_PI, fmt::Debug, sync::Arc};

use glam::Vec3;
use rand::{Rng, RngCore};

use crate::{
    hit::HitRecord,
    onb::Onb,
    texture::{SolidColor, Texture},
    util::{random_cosine_direction, random_unit_vec3},
};

// Both unit directions point away from the hit. wo points back towards the camera.
#[derive(Default)]
pub struct BsdfEval {
    pub value: Vec3, // BSDF times |normal dot wi|, or the phase function for a volume
    pub pdf: f32,    // probability density per unit solid angle
}

pub enum BsdfSample {
    Direction(Vec3),
    // Perfect mirrors and smooth glass have no finite directional density.
    Delta { direction: Vec3, weight: Vec3 },
}

pub trait Bsdf: Send + Sync + Debug {
    fn evaluate(&self, hit: &HitRecord, wo: Vec3, wi: Vec3) -> BsdfEval;

    fn sample(&self, hit: &HitRecord, wo: Vec3, rng: &mut dyn RngCore) -> Option<BsdfSample>;

    fn emitted(&self, _hit: &HitRecord) -> Vec3 {
        Vec3::ZERO
    }

    fn shadow_transmission(&self, _hit: &HitRecord) -> Vec3 {
        Vec3::ZERO
    }

    // How often to aim directly at a light instead of sampling the BSDF.
    fn light_probability(&self) -> f32 {
        0.5
    }
}

// Layer weights and roughnesses range from 0 to 1. Emission is linear RGB radiance.
#[derive(Clone, Debug)]
pub struct PrincipledBsdf {
    pub base_color: Arc<dyn Texture>,
    pub roughness: f32,
    pub metallic: f32,
    pub transmission: f32,
    pub ior: f32,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    pub sheen: f32,
    pub emission: Vec3,
}

impl PrincipledBsdf {
    pub fn new(base_color: Arc<dyn Texture>) -> Self {
        Self {
            base_color,
            roughness: 0.5,
            metallic: 0.0,
            transmission: 0.0,
            ior: 1.5,
            clearcoat: 0.0,
            clearcoat_roughness: 0.1,
            sheen: 0.0,
            emission: Vec3::ZERO,
        }
    }

    pub fn from_rgb(r: f32, g: f32, b: f32) -> Self {
        Self::new(Arc::new(SolidColor::from_rgb(r, g, b)))
    }

    fn color(&self, hit: &HitRecord) -> Vec3 {
        self.base_color
            .value(hit.uv, hit.point)
            .clamp(Vec3::ZERO, Vec3::ONE)
    }

    fn eta(&self, hit: &HitRecord) -> f32 {
        let ior = self.ior.max(1.0);
        if hit.front_face { ior } else { ior.recip() }
    }

    fn diffuse_weight(&self) -> f32 {
        (1.0 - self.metallic) * (1.0 - self.transmission)
    }

    // Sampling probabilities, separate from the physical strengths of the layers.
    fn probabilities(&self) -> (f32, f32, f32) {
        let coat = 0.2 * self.clearcoat;
        let diffuse = (1.0 - coat) * 0.75 * self.diffuse_weight();
        (diffuse, coat, 1.0 - diffuse - coat)
    }

    fn reflection(&self, color: Vec3, fresnel: f32, oh: f32) -> Vec3 {
        let metal = color.lerp(Vec3::ONE, schlick_weight(oh));
        Vec3::splat(fresnel).lerp(metal, self.metallic)
    }

    fn transmission_weight(&self, fresnel: f32) -> f32 {
        (1.0 - self.metallic) * self.transmission * (1.0 - fresnel)
    }

    fn under_coat(&self, no: f32, ni: f32) -> f32 {
        (1.0 - self.clearcoat * coat_fresnel(no)) * (1.0 - self.clearcoat * coat_fresnel(ni))
    }
}

impl Bsdf for PrincipledBsdf {
    fn shadow_transmission(&self, hit: &HitRecord) -> Vec3 {
        if self.transmission == 0.0 || self.metallic == 1.0 {
            return Vec3::ZERO;
        }
        // Approximate straight-through shadows with the same tint per interface as glass.
        self.color(hit).map(f32::sqrt) * ((1.0 - self.metallic) * self.transmission)
    }

    fn emitted(&self, hit: &HitRecord) -> Vec3 {
        if hit.front_face {
            self.emission
        } else {
            Vec3::ZERO
        }
    }

    fn evaluate(&self, hit: &HitRecord, wo: Vec3, wi: Vec3) -> BsdfEval {
        let n = hit.normal;
        let no = n.dot(wo).min(1.0);
        let ni = n.dot(wi).clamp(-1.0, 1.0);
        if no <= 0.0 || ni == 0.0 {
            return BsdfEval::default();
        }

        let eta = self.eta(hit);
        let (p_diffuse, p_coat, p_base) = self.probabilities();
        let alpha = roughness_to_alpha(self.roughness);
        let under_coat = self.under_coat(no, ni.abs());

        if ni < 0.0 {
            // The refracting microfacet normal follows Snell's law.
            if self.transmission == 0.0 || self.metallic == 1.0 || alpha == 0.0 || eta == 1.0 {
                return BsdfEval::default();
            }
            let mut h = (wo + eta * wi).normalize_or_zero();
            if n.dot(h) < 0.0 {
                h = -h;
            }
            let oh = wo.dot(h);
            let ih = wi.dot(h);
            if oh <= 0.0 || ih >= 0.0 {
                return BsdfEval::default();
            }

            let nh = n.dot(h).min(1.0);
            let transmit = self.transmission_weight(dielectric_fresnel(oh, eta));
            // Convert the density of half vectors to a density of refracted directions.
            let denom = oh + eta * ih;
            if denom == 0.0 {
                return BsdfEval::default();
            }
            let jacobian = eta * eta * ih.abs() / (denom * denom);
            let d = ggx(alpha, nh);
            let g = smith(alpha, no) * smith(alpha, -ni);
            let scale = transmit * d * jacobian;
            // Split the tint over entry and exit. Radiance scales by 1 / eta².
            return BsdfEval {
                value: self.color(hit).map(f32::sqrt)
                    * (under_coat * scale * g * oh / (no * eta * eta)),
                pdf: p_base * scale * nh,
            };
        }

        let h = (wo + wi).normalize_or_zero();
        let nh = n.dot(h).min(1.0);
        let oh = wo.dot(h).min(1.0);
        if oh <= 0.0 {
            return BsdfEval::default();
        }

        let color = self.color(hit);
        let f = dielectric_fresnel(oh, eta);
        let mut value = Vec3::ZERO;
        let mut pdf = p_diffuse * ni * FRAC_1_PI;
        if p_diffuse > 0.0 {
            // Burley diffuse and a tinted grazing sheen.
            let fd90 = 0.5 + 2.0 * self.roughness * oh * oh;
            let fd = (1.0 + (fd90 - 1.0) * schlick_weight(no))
                * (1.0 + (fd90 - 1.0) * schlick_weight(ni));
            let sheen = self.sheen * schlick_weight(oh);
            let diffuse = color * (fd * FRAC_1_PI) + color.map(f32::sqrt) * sheen;
            value += diffuse * (self.diffuse_weight() * ni * (1.0 - f));
        }

        // GGX reflection. Smooth layers are handled only by sample().
        if alpha > 0.0 {
            let d = ggx(alpha, nh);
            let g = smith(alpha, no) * smith(alpha, ni);
            value += self.reflection(color, f, oh) * (d * g / (4.0 * no));
            pdf += p_base * (1.0 - self.transmission_weight(f)) * d * nh / (4.0 * oh);
        }
        value *= under_coat;

        let coat_alpha = roughness_to_alpha(self.clearcoat_roughness);
        if p_coat > 0.0 && coat_alpha > 0.0 {
            let d = ggx(coat_alpha, nh);
            let g = smith(coat_alpha, no) * smith(coat_alpha, ni);
            value += Vec3::splat(self.clearcoat * coat_fresnel(oh) * d * g / (4.0 * no));
            pdf += p_coat * d * nh / (4.0 * oh);
        }
        BsdfEval { value, pdf }
    }

    fn sample(&self, hit: &HitRecord, wo: Vec3, rng: &mut dyn RngCore) -> Option<BsdfSample> {
        let n = hit.normal;
        let (p_diffuse, p_coat, p_base) = self.probabilities();
        let choice = rng.random::<f32>();
        if choice < p_diffuse {
            let wi = Onb::new(n).transform(random_cosine_direction(rng));
            return Some(BsdfSample::Direction(wi));
        }

        let coat = choice < p_diffuse + p_coat;
        let roughness = if coat {
            self.clearcoat_roughness
        } else {
            self.roughness
        };
        let alpha = roughness_to_alpha(roughness);
        let h = if alpha == 0.0 {
            n
        } else {
            sample_ggx(n, alpha, rng)
        };
        let oh = wo.dot(h);
        let eta = self.eta(hit);
        let f = dielectric_fresnel(oh, eta);
        let transmit = self.transmission_weight(f);
        let refract = !coat && transmit > 0.0 && rng.random::<f32>() < transmit;
        // With matching indices refraction goes straight through every facet.
        if refract && eta == 1.0 {
            let no = n.dot(wo);
            return Some(BsdfSample::Delta {
                direction: -wo,
                weight: self.color(hit).map(f32::sqrt) * (self.under_coat(no, no) / p_base),
            });
        }
        if oh <= 0.0 {
            return None;
        }
        let wi = if refract {
            (-wo).refract(h, eta.recip())
        } else {
            (-wo).reflect(h)
        };
        // A sampled facet may send the ray back into the wrong hemisphere.
        let ni = n.dot(wi);
        if (refract && ni >= 0.0) || (!refract && ni <= 0.0) {
            return None;
        }
        if alpha > 0.0 {
            return Some(BsdfSample::Direction(wi));
        }

        // Divide the discrete response by the chance of selecting that event.
        let under_coat = self.under_coat(n.dot(wo), ni.abs());
        let weight = if coat {
            Vec3::splat(self.clearcoat * coat_fresnel(oh) / p_coat)
        } else if refract {
            self.color(hit).map(f32::sqrt) * (under_coat / (p_base * eta * eta))
        } else {
            self.reflection(self.color(hit), f, oh) * (under_coat / (p_base * (1.0 - transmit)))
        };
        Some(BsdfSample::Delta {
            direction: wi,
            weight,
        })
    }

    fn light_probability(&self) -> f32 {
        // A narrow highlight is much easier to find by sampling the material.
        0.5 * self.diffuse_weight().max(self.roughness)
    }
}

fn schlick_weight(cosine: f32) -> f32 {
    (1.0 - cosine.clamp(0.0, 1.0)).powi(5)
}

fn coat_fresnel(cosine: f32) -> f32 {
    0.04 + 0.96 * schlick_weight(cosine)
}

// eta is the index of the transmitted medium divided by that of the incident medium.
fn dielectric_fresnel(cosine: f32, eta: f32) -> f32 {
    if eta == 1.0 {
        return 0.0;
    }
    let cosine = cosine.clamp(0.0, 1.0);
    let sin2_t = (1.0 - cosine * cosine) / (eta * eta);
    if sin2_t >= 1.0 {
        return 1.0; // total internal reflection
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let rs = (cosine - eta * cos_t) / (cosine + eta * cos_t);
    let rp = (eta * cosine - cos_t) / (eta * cosine + cos_t);
    0.5 * (rs * rs + rp * rp)
}

fn roughness_to_alpha(roughness: f32) -> f32 {
    if roughness <= 0.0 {
        0.0
    } else {
        (roughness * roughness).max(0.002)
    }
}

fn ggx(alpha: f32, nh: f32) -> f32 {
    let denom = (1.0 - nh * nh) + (alpha * nh).powi(2);
    FRAC_1_PI * alpha * alpha / (denom * denom)
}

fn smith(alpha: f32, cosine: f32) -> f32 {
    let c2 = cosine * cosine;
    2.0 * cosine / (cosine + (c2 + alpha * alpha * (1.0 - c2)).sqrt())
}

fn sample_ggx(n: Vec3, alpha: f32, rng: &mut dyn RngCore) -> Vec3 {
    let u = rng.random::<f32>();
    let slope = alpha * (u / (1.0 - u)).sqrt();
    let phi = std::f32::consts::TAU * rng.random::<f32>();
    let local = Vec3::new(slope * phi.cos(), slope * phi.sin(), 1.0).normalize();
    Onb::new(n).transform(local)
}

#[derive(Clone, Debug)]
pub struct DiffuseLight {
    pub texture: Arc<dyn Texture>,
    pub strength: f32,
}

impl Bsdf for DiffuseLight {
    fn evaluate(&self, _hit: &HitRecord, _wo: Vec3, _wi: Vec3) -> BsdfEval {
        BsdfEval::default()
    }

    fn sample(&self, _hit: &HitRecord, _wo: Vec3, _rng: &mut dyn RngCore) -> Option<BsdfSample> {
        None
    }

    fn emitted(&self, hit: &HitRecord) -> Vec3 {
        if hit.front_face {
            self.texture.value(hit.uv, hit.point) * self.strength
        } else {
            Vec3::ZERO
        }
    }

    fn light_probability(&self) -> f32 {
        0.0
    }
}

#[derive(Clone, Debug)]
pub struct Isotropic {
    pub texture: Arc<dyn Texture>,
}

impl Bsdf for Isotropic {
    fn evaluate(&self, hit: &HitRecord, _wo: Vec3, _wi: Vec3) -> BsdfEval {
        let pdf = FRAC_1_PI * 0.25;
        BsdfEval {
            value: self.texture.value(hit.uv, hit.point) * pdf,
            pdf,
        }
    }

    fn sample(&self, _hit: &HitRecord, _wo: Vec3, rng: &mut dyn RngCore) -> Option<BsdfSample> {
        Some(BsdfSample::Direction(random_unit_vec3(rng)))
    }
}
