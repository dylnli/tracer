use std::sync::Arc;

use rand::RngCore;

use crate::{
    aabb::Aabb,
    hit::{HitRecord, Hittable},
    hittable_list::HittableList,
    interval::Interval,
    ray::Ray,
};

#[derive(Debug)]
struct Node {
    bbox: Aabb,
    first: usize,
    count: usize,
    // Index just past this subtree. A miss skips both children.
    next: usize,
}

#[derive(Debug)]
pub struct Bvh<T> {
    objects: Vec<T>,
    nodes: Vec<Node>,
}

impl<T> Bvh<T> {
    pub fn new(objects: impl IntoIterator<Item = T>, bounds: impl Fn(&T) -> Aabb) -> Self {
        // Cache bounds during partitioning, then keep only the reordered objects.
        let mut items: Vec<_> = objects.into_iter().map(|obj| (bounds(&obj), obj)).collect();
        let mut nodes = Vec::new();
        Self::build(&mut items, 0, &mut nodes);
        let objects = items.into_iter().map(|(_, obj)| obj).collect();
        Self { objects, nodes }
    }

    fn build(items: &mut [(Aabb, T)], first: usize, nodes: &mut Vec<Node>) {
        let mut bbox = Aabb::EMPTY;
        for (bounds, _) in items.iter() {
            bbox.merge(*bounds);
        }

        let index = nodes.len();
        nodes.push(Node {
            bbox,
            first,
            count: items.len(),
            next: index + 1,
        });

        if items.len() <= 4 {
            return;
        }

        // Split at the median of the bounding box centers along the longest axis.
        let axis = bbox.longest_axis();
        let mid = items.len() / 2;
        items.select_nth_unstable_by(mid, |(a, _), (b, _)| {
            (a[axis].min + a[axis].max).total_cmp(&(b[axis].min + b[axis].max))
        });

        let (left, right) = items.split_at_mut(mid);
        Self::build(left, first, nodes);
        Self::build(right, first + mid, nodes);
        nodes[index].count = 0;
        nodes[index].next = nodes.len();
    }

    pub fn bounds(&self) -> Aabb {
        self.nodes[0].bbox
    }

    pub fn closest_hit<'a, R>(
        &'a self,
        ray: Ray,
        mut ray_t: Interval,
        mut intersect: impl FnMut(&'a T, Interval) -> Option<(f32, R)>,
    ) -> Option<(f32, &'a T, R)> {
        let inv_direction = ray.direction.recip();
        let mut result = None;
        let mut index = 0;
        while index < self.nodes.len() {
            let node = &self.nodes[index];
            if !node.bbox.hit(ray, inv_direction, ray_t) {
                index = node.next;
                continue;
            }

            // Branches have no objects. Their left child immediately follows.
            for object in &self.objects[node.first..node.first + node.count] {
                if let Some((t, hit)) = intersect(object, ray_t) {
                    ray_t.max = t;
                    result = Some((t, object, hit));
                }
            }
            index += 1;
        }
        result
    }
}

impl Bvh<Arc<dyn Hittable>> {
    pub fn from_hittable_list(list: HittableList) -> Self {
        Self::new(list.objects, |object| object.bounding_box())
    }
}

impl Hittable for Bvh<Arc<dyn Hittable>> {
    fn hit(&self, ray: Ray, ray_t: Interval, rng: &mut dyn RngCore) -> Option<HitRecord<'_>> {
        self.closest_hit(ray, ray_t, |object, interval| {
            let hit = object.hit(ray, interval, rng)?;
            Some((hit.t, hit))
        })
        .map(|(_, _, hit)| hit)
    }

    fn bounding_box(&self) -> Aabb {
        self.bounds()
    }
}
