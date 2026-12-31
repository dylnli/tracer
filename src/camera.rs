use std::sync::atomic::{AtomicU32, Ordering};

use glam::Vec3;
use rand::Rng;
use rayon::iter::ParallelIterator;

use crate::{
    color::vec3_to_rgb8, hit::Hittable, hittable_list::HittableList, interval::Interval,
    material::BsdfSample, ray::Ray, util::random_in_unit_disk,
};

#[derive(Debug)]
pub struct Camera {
    image_width: u32,
    image_height: u32,
    center: Vec3,
    pixel_samples_scale: f32, // rename?
    sqrt_spp: u32,
    recip_sqrt_spp: f32, // 1 / sqrt(samples per pixel)
    max_depth: i32,
    background_color: Vec3,
    pixel00_loc: Vec3,
    pixel_delta_u: Vec3,
    pixel_delta_v: Vec3,
    defocus_angle: f32,
    defocus_disk_u: Vec3,
    defocus_disk_v: Vec3,
}

impl Camera {
    pub fn render_threaded(
        &self,
        world: &impl Hittable,
        lights: &HittableList,
        imgbuf: &mut image::RgbImage,
    ) {
        let start = std::time::Instant::now();

        let pixels_done = AtomicU32::new(0);
        let total_pixels = self.image_width * self.image_height;
        let progress_step = total_pixels.div_ceil(100);
        imgbuf
            .par_enumerate_pixels_mut()
            .for_each_init(rand::rng, |rng, (x, y, pixel)| {
                let mut pixel_color = Vec3::ZERO;
                for s_y in 0..self.sqrt_spp {
                    for s_x in 0..self.sqrt_spp {
                        let ray = self.get_ray(x, y, s_x, s_y, rng);
                        pixel_color += self.ray_color(ray, self.max_depth, world, lights, rng);
                    }
                }

                *pixel = vec3_to_rgb8(self.pixel_samples_scale * pixel_color);
                let done = pixels_done.fetch_add(1, Ordering::Relaxed) + 1;
                if done.is_multiple_of(progress_step) || done == total_pixels {
                    eprint!("\rProgress: {}%", 100 * done as u64 / total_pixels as u64);
                }
            });
        eprintln!();
        eprintln!("Done.");

        eprintln!("Rendering finished in {:?}", start.elapsed());
    }

    pub fn render(
        &self,
        world: &impl Hittable,
        lights: &HittableList,
        imgbuf: &mut image::RgbImage,
        rng: &mut impl Rng,
    ) {
        let start = std::time::Instant::now();

        let mut pixel_num = 1;
        for (x, y, pixel) in imgbuf.enumerate_pixels_mut() {
            eprint!(
                "\rPixel {}/{}",
                pixel_num,
                self.image_width * self.image_height
            );

            let mut pixel_color = Vec3::ZERO;
            for s_y in 0..self.sqrt_spp {
                for s_x in 0..self.sqrt_spp {
                    let ray = self.get_ray(x, y, s_x, s_y, rng);
                    pixel_color += self.ray_color(ray, self.max_depth, world, lights, rng);
                }
            }

            *pixel = vec3_to_rgb8(self.pixel_samples_scale * pixel_color);
            pixel_num += 1;
        }
        eprintln!();
        eprintln!("Done.");

        eprintln!("Rendering finished in {:?}", start.elapsed());
    }

    pub fn new(
        image_width: u32,
        image_height: u32,
        vfov: f32,
        lookfrom: Vec3,
        lookat: Vec3,
        view_up: Vec3,
        defocus_angle: f32,
        focus_dist: f32,
        samples_per_pixel: u32,
        max_depth: i32,
        background_color: Vec3,
    ) -> Self {
        let aspect_ratio = image_width as f32 / image_height as f32;

        let center = lookfrom;

        let sqrt_spp = samples_per_pixel.isqrt();
        // let pixel_samples_scale = 1.0 / samples_per_pixel as f32;
        let pixel_samples_scale = 1.0 / (sqrt_spp * sqrt_spp) as f32;
        let recip_sqrt_spp = 1.0 / sqrt_spp as f32;

        // Determine viewport dimensions
        // let focal_length: f32 = (lookfrom - lookat).length();
        let theta = vfov.to_radians();
        let h = (theta / 2.0).tan();
        let viewport_height: f32 = 2.0 * h * focus_dist;
        let viewport_width = viewport_height * aspect_ratio;

        // Calculate the u, v, w unit basis vectors for the camera coordinate frame
        let w = (lookfrom - lookat).normalize(); // into camera from lookat
        let u = view_up.cross(w).normalize(); // to camera right
        let v = w.cross(u); // to camera up

        // Calculate the vectors across the horizontal and down the vertical viewport edges
        let viewport_u: Vec3 = viewport_width * u;
        let viewport_v: Vec3 = viewport_height * -v;

        // Calculate the horizontal and vertical delta vectors from pixel to pixel
        let pixel_delta_u: Vec3 = viewport_u / image_width as f32;
        let pixel_delta_v: Vec3 = viewport_v / image_height as f32;

        // Calculate the location of the upper left pixel
        let viewport_upper_left =
            center - focus_dist * w - viewport_u / 2 as f32 - viewport_v / 2 as f32;
        let pixel00_loc = viewport_upper_left + 0.5 * (pixel_delta_u + pixel_delta_v);

        // Calculate the camera defocus disk basis vectors
        let defocus_radius = focus_dist * (defocus_angle / 2.0).to_radians().tan();
        let defocus_disk_u = u * defocus_radius;
        let defocus_disk_v = v * defocus_radius;

        Self {
            image_width,
            image_height,
            // aspect_ratio,
            // vfov,
            // lookfrom,
            // lookat,
            // view_up,
            center,
            // samples_per_pixel,
            pixel_samples_scale,
            sqrt_spp,
            recip_sqrt_spp,
            max_depth,
            background_color,
            pixel00_loc,
            pixel_delta_u,
            pixel_delta_v,
            // u,
            // v,
            // w,
            defocus_angle,
            // focus_dist,
            defocus_disk_u,
            defocus_disk_v,
        }
    }

    // Construct a camera ray originating from the defocus disk and directed at a randomly sampled point around the pixel location x, y
    // for stratified sample square s_x, s_y
    // Stratify pixel into sqrt_spp x sqrt_spp square grid
    fn get_ray(&self, x: u32, y: u32, s_x: u32, s_y: u32, rng: &mut impl Rng) -> Ray {
        // let offset = Self::sample_square(rng);
        let offset = self.sample_square_stratified(s_x, s_y, rng);
        let pixel_sample = self.pixel00_loc
            + (x as f32 + offset.x) * self.pixel_delta_u
            + (y as f32 + offset.y) * self.pixel_delta_v;

        // let ray_origin = self.center;
        let ray_origin = if self.defocus_angle <= 0.0 {
            self.center
        } else {
            self.defocus_disk_sample(rng)
        };
        let ray_direction = pixel_sample - ray_origin;

        Ray::new(ray_origin, ray_direction)
    }

    // random point in subpixel in stratified grid unit square [-0.5, -0.5]-[+0.5, +0.5]
    fn sample_square_stratified(&self, s_x: u32, s_y: u32, rng: &mut impl Rng) -> Vec3 {
        Vec3::new(
            ((s_x as f32 + rng.random::<f32>()) * self.recip_sqrt_spp) - 0.5,
            ((s_y as f32 + rng.random::<f32>()) * self.recip_sqrt_spp) - 0.5,
            0.0,
        )
    }

    // random point in [-0.5, -0.5]-[+0.5, +0.5] unit square
    fn sample_square(rng: &mut impl Rng) -> Vec3 {
        Vec3::new(
            rng.random_range(-0.5..=0.5),
            rng.random_range(-0.5..=0.5),
            0.0,
        )
    }

    // random point in the camera defocus disk
    fn defocus_disk_sample(&self, rng: &mut impl Rng) -> Vec3 {
        let point = random_in_unit_disk(rng);
        self.center + (point.x * self.defocus_disk_u) + (point.y * self.defocus_disk_v)
    }

    fn ray_color(
        &self,
        ray: Ray,
        depth: i32,
        world: &impl Hittable,
        lights: &HittableList,
        rng: &mut impl rand::Rng,
    ) -> Vec3 {
        if depth <= 0 {
            return Vec3::ZERO;
        }

        let Some(hit) = world.hit(ray, Interval::new(0.001, f32::INFINITY), rng) else {
            return self.background_color;
        };

        let bsdf = hit.material;
        let mut direct = bsdf.emitted(&hit);
        let wo = -ray.direction.normalize();

        for light in &lights.directional_lights {
            let wi = light.sample_direction(rng);
            let value = bsdf.evaluate(&hit, wo, wi).value;
            if value == Vec3::ZERO {
                continue;
            }

            let mut radiance = light.color * light.intensity;
            if light.cast_shadows {
                let shadow = Ray::new(hit.point, wi);
                let mut interval = Interval::new(0.001, f32::INFINITY);
                while let Some(blocker) = world.hit(shadow, interval, rng) {
                    radiance *= blocker.material.shadow_transmission(&blocker);
                    if radiance == Vec3::ZERO {
                        break;
                    }
                    interval.min = blocker.t + 0.001;
                }
            }
            direct += value * radiance;
        }

        let p_light = if lights.objects.is_empty() {
            0.0
        } else {
            bsdf.light_probability()
        };
        let sample = if p_light > 0.0 && rng.random::<f32>() < p_light {
            BsdfSample::Direction(lights.random(hit.point, rng).normalize())
        } else if let Some(sample) = bsdf.sample(&hit, wo, rng) {
            sample
        } else {
            return direct;
        };

        let (direction, weight) = match sample {
            BsdfSample::Direction(wi) => {
                let eval = bsdf.evaluate(&hit, wo, wi);
                if eval.value == Vec3::ZERO {
                    return direct;
                }

                // Either sampler could have generated wi. Use the full mixture density.
                let mut pdf = (1.0 - p_light) * eval.pdf;
                if p_light > 0.0 {
                    pdf += p_light * lights.pdf_value(hit.point, wi, rng);
                }
                if !pdf.is_finite() || pdf <= 0.0 {
                    return direct;
                }
                (wi, eval.value / pdf)
            }
            BsdfSample::Delta { direction, weight } => (direction, weight / (1.0 - p_light)),
        };

        let scattered = Ray::new(hit.point, direction);
        direct + weight * self.ray_color(scattered, depth - 1, world, lights, rng)
    }
}
