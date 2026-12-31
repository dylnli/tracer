use std::sync::Arc;

use glam::Vec3;
use rand::{Rng, RngCore};

use crate::{
    aabb::Aabb,
    hit::{HitRecord, Hittable},
    interval::Interval,
    ray::Ray,
};

#[derive(Debug)]
pub struct HittableList {
    pub objects: Vec<Arc<dyn Hittable>>,
    bbox: Aabb,
}

impl HittableList {
    pub const fn new() -> Self {
        Self {
            objects: Vec::new(),
            bbox: Aabb::EMPTY,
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
