use std::sync::Arc;

use glam::Vec3;
use rand::{Rng, RngCore};

use crate::{
    aabb::Aabb,
    hit::{HitRecord, Hittable},
    interval::Interval,
    onb::Onb,
    ray::Ray,
};

#[derive(Debug)]
pub struct DirectionalLight {
    pub direction: Vec3, // Direction the light travels
    pub color: Vec3,
    pub intensity: f32,
    pub angular_diameter: f32, // Degrees
    pub cast_shadows: bool,
}

impl DirectionalLight {
    pub fn sample_direction(&self, rng: &mut dyn RngCore) -> Vec3 {
        let to_light = -self.direction;
        if self.angular_diameter <= 0.0 {
            return to_light;
        }

        // Sample uniformly in solid angle over the light's apparent disk.
        let radius = 0.5 * self.angular_diameter.min(180.0).to_radians();
        let z = 1.0 - rng.random::<f32>() * (1.0 - radius.cos());
        let r = (1.0 - z * z).sqrt();
        let phi = std::f32::consts::TAU * rng.random::<f32>();
        Onb::new(to_light).transform(Vec3::new(r * phi.cos(), r * phi.sin(), z))
    }
}

#[derive(Debug)]
pub struct HittableList {
    pub objects: Vec<Arc<dyn Hittable>>,
    pub directional_lights: Vec<DirectionalLight>,
    bbox: Aabb,
}

impl HittableList {
    pub const fn new() -> Self {
        Self {
            objects: Vec::new(),
            directional_lights: Vec::new(),
            bbox: Aabb::EMPTY,
        }
    }

    pub fn add_directional(&mut self, mut light: DirectionalLight) {
        if let Some(direction) = light.direction.try_normalize() {
            light.direction = direction;
            self.directional_lights.push(light);
        }
    }

    pub fn add(&mut self, object: Arc<dyn Hittable>) {
        self.bbox.merge(object.bounding_box());
        self.objects.push(object);
    }
}

impl Hittable for HittableList {
    fn hit(&self, ray: Ray, ray_t: Interval, rng: &mut dyn RngCore) -> Option<HitRecord<'_>> {
        let mut result = None;
        let mut closest = ray_t.max;

        for object in &self.objects {
            if let Some(hit_record) = object.hit(ray, Interval::new(ray_t.min, closest), rng) {
                closest = hit_record.t;
                result = Some(hit_record);
            }
        }

        result
    }

    fn bounding_box(&self) -> Aabb {
        self.bbox
    }

    fn pdf_value(&self, origin: Vec3, direction: Vec3, rng: &mut dyn RngCore) -> f32 {
        let weight = 1.0 / self.objects.len() as f32; // TODO: add specifiable weights
        let mut sum = 0.0;

        for object in &self.objects {
            sum += weight * object.pdf_value(origin, direction, rng);
        }

        sum
    }

    fn random(&self, origin: Vec3, rng: &mut dyn RngCore) -> Vec3 {
        self.objects[rng.random_range(0..self.objects.len())].random(origin, rng)
    }
}
