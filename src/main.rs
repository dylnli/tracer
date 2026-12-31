mod aabb;
mod bvh;
mod camera;
mod color;
mod constant_medium;
mod hit;
mod hittable_list;
mod interval;
mod material;
mod mesh;
mod onb;
mod quad;
mod ray;
mod sphere;
mod texture;
mod transform;
mod util;

use std::{path::Path, sync::Arc};

use glam::{Mat4, Quat, Vec2, Vec3, vec3};

use crate::{
    bvh::Bvh,
    camera::Camera,
    hittable_list::{DirectionalLight, HittableList},
    material::{DiffuseLight, PrincipledBsdf},
    mesh::load_obj_meshes,
    quad::Quad,
    sphere::Sphere,
    texture::{SolidColor, SpatialChecker},
    transform::Transform,
};

fn main() -> anyhow::Result<()> {
    let mut world = HittableList::new();
    let mut lights = HittableList::new();

    // A subtle pattern makes it easier to see the refraction through the glass.
    let tiles = Arc::new(SpatialChecker::new(
        0.65,
        Arc::new(SolidColor::from_rgb(0.15, 0.19, 0.23)),
        Arc::new(SolidColor::from_rgb(0.08, 0.11, 0.15)),
    ));
    world.add(Arc::new(Quad::new(
        vec3(-12.0, -0.0001, 8.0),
        vec3(24.0, 0.0, 0.0),
        vec3(0.0, 0.0, -16.0),
        [Vec2::ZERO; 4],
        Arc::new(PrincipledBsdf {
            roughness: 0.32,
            ..PrincipledBsdf::new(tiles)
        }),
    )));
    world.add(Arc::new(Quad::new(
        vec3(-12.0, 0.0, -4.5),
        vec3(24.0, 0.0, 0.0),
        vec3(0.0, 12.0, 0.0),
        [Vec2::ZERO; 4],
        Arc::new(PrincipledBsdf::from_rgb(0.095, 0.19, 0.29)),
    )));

    // Polished gold and a rough sample of the same metal.
    let gold = PrincipledBsdf {
        metallic: 1.0,
        roughness: 0.36,
        ..PrincipledBsdf::from_rgb(1.0, 0.59, 0.21)
    };
    world.add(Arc::new(Sphere::new(
        vec3(0.86, 0.43, 1.50),
        0.43,
        Arc::new(PrincipledBsdf {
            roughness: 0.6,
            ..gold.clone()
        }),
    )));

    // The OBJ resources aren't tracked by git
    let model = Path::new("resources/monkey.obj");
    let cube = Path::new("resources/cube.obj");
    let gold = Arc::new(gold);
    if model.try_exists()? && cube.try_exists()? {
        let stand = Arc::new(PrincipledBsdf {
            roughness: 0.34,
            ..PrincipledBsdf::from_rgb(0.022, 0.032, 0.05)
        });
        let pedestal = Mat4::from_scale_rotation_translation(
            vec3(2.2, 0.28, 2.2),
            Quat::from_rotation_y(-0.19),
            vec3(0.0, 0.14, -0.55),
        );
        for mesh in load_obj_meshes(cube, stand)? {
            world.add(Arc::new(Transform::new(Arc::new(mesh), &pedestal)));
        }

        // The lowest vertex in monkey.obj is at y = -0.984375.
        let transform = Mat4::from_scale_rotation_translation(
            Vec3::splat(1.24),
            Quat::from_rotation_y(-0.32),
            vec3(0.0, 0.28 + 1.24 * 0.984375, -0.55),
        );
        for mesh in load_obj_meshes(model, gold)? {
            world.add(Arc::new(Transform::new(Arc::new(mesh), &transform)));
        }
    } else {
        world.add(Arc::new(Sphere::new(vec3(0.0, 1.24, -0.55), 1.24, gold)));
    }

    let glass = Arc::new(PrincipledBsdf {
        transmission: 1.0,
        ior: 1.5,
        roughness: 0.0,
        ..PrincipledBsdf::from_rgb(0.38, 0.99, 0.88)
    });
    world.add(Arc::new(Sphere::new(vec3(-2.1, 0.84, 0.62), 0.84, glass)));

    let frosted = Arc::new(PrincipledBsdf {
        transmission: 1.0,
        roughness: 0.34,
        ..PrincipledBsdf::from_rgb(0.72, 0.93, 1.0)
    });
    world.add(Arc::new(Sphere::new(
        vec3(-0.98, 0.36, 1.55),
        0.36,
        frosted,
    )));

    let lacquer = Arc::new(PrincipledBsdf {
        roughness: 0.48,
        clearcoat: 1.0,
        clearcoat_roughness: 0.12,
        ..PrincipledBsdf::from_rgb(0.9, 0.05, 0.008)
    });
    world.add(Arc::new(Sphere::new(vec3(2.14, 0.78, 0.55), 0.78, lacquer)));

    // Lights
    let key = Arc::new(Quad::new(
        vec3(-0.6, 3.5, 4.9),
        vec3(-4.0, 0.0, 0.0),
        vec3(0.0, 2.4, -3.7),
        [Vec2::ZERO; 4],
        Arc::new(DiffuseLight {
            texture: Arc::new(SolidColor::from_rgb(1.0, 0.89, 0.78)),
            strength: 6.0,
        }),
    ));
    let rim = Arc::new(Quad::new(
        vec3(5.4, 0.5, -3.6),
        vec3(0.0, 0.0, 3.0),
        vec3(0.0, 4.0, 0.0),
        [Vec2::ZERO; 4],
        Arc::new(DiffuseLight {
            texture: Arc::new(SolidColor::from_rgb(0.64, 0.81, 1.0)),
            strength: 7.5,
        }),
    ));
    world.add(key.clone());
    world.add(rim.clone());
    lights.add(key);
    lights.add(rim);
    lights.add_directional(DirectionalLight {
        direction: vec3(-0.65, -1.0, -0.25),
        color: vec3(1.0, 0.92, 0.75),
        intensity: 0.6,
        angular_diameter: 0.53,
        cast_shadows: true,
    });

    let bvh = Bvh::from_hittable_list(world);
    let image_width = 960;
    let image_height = 576;
    let camera = Camera::new(
        image_width,
        image_height,
        23.5,
        vec3(0.0, 2.95, 10.3),
        vec3(0.0, 1.22, 0.0),
        Vec3::Y,
        0.0,
        1.0,
        1024,
        10,
        vec3(0.16, 0.19, 0.26),
    );

    let mut imgbuf = image::RgbImage::new(image_width, image_height);
    camera.render_threaded(&bvh, &lights, &mut imgbuf);
    imgbuf.save("output.png")?;

    Ok(())
}
