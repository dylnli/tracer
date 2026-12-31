use std::ops::{Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Sub, SubAssign};

use glam::Vec3;

use crate::{interval::Interval, ray::Ray};

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Aabb {
    pub x: Interval,
    pub y: Interval,
    pub z: Interval,
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb::new(Interval::EMPTY, Interval::EMPTY, Interval::EMPTY);

    pub const EVERYTHING: Aabb = Aabb::new(
        Interval::EVERYTHING,
        Interval::EVERYTHING,
        Interval::EVERYTHING,
    );

    pub const fn new(x: Interval, y: Interval, z: Interval) -> Self {
        let mut out = Self { x, y, z };
        out.pad_to_mins();
        out
    }

    pub fn from_corners(a: Vec3, b: Vec3) -> Self {
        let min = a.min(b);
        let max = a.max(b);

        Self::new(
            Interval::new(min.x, max.x),
            Interval::new(min.y, max.y),
            Interval::new(min.z, max.z),
        )
    }

    pub const fn merged(a: Self, b: Self) -> Self {
        Self::new(
            Interval::enclosing(a.x, b.x),
            Interval::enclosing(a.y, b.y),
            Interval::enclosing(a.z, b.z),
        )
    }

    pub const fn merge(&mut self, other: Self) {
        self.x = Interval::enclosing(self.x, other.x);
        self.y = Interval::enclosing(self.y, other.y);
        self.z = Interval::enclosing(self.z, other.z);
    }

    pub const fn pad_to_mins(&mut self) {
        const DELTA: f32 = 0.001;
        if self.x.size() < DELTA {
            self.x.expand(DELTA);
        }
        if self.y.size() < DELTA {
            self.y.expand(DELTA);
        }
        if self.z.size() < DELTA {
            self.z.expand(DELTA);
        }
    }

    #[inline]
    pub fn hit(&self, ray: Ray, inv_direction: Vec3, mut ray_t: Interval) -> bool {
        for axis in 0..3 {
            let bounds = self[axis];
            if ray.direction[axis] == 0.0 {
                if !bounds.contains(ray.origin[axis]) {
                    return false;
                }
                continue;
            }

            let t0 = (bounds.min - ray.origin[axis]) * inv_direction[axis];
            let t1 = (bounds.max - ray.origin[axis]) * inv_direction[axis];
            ray_t.min = ray_t.min.max(t0.min(t1));
            ray_t.max = ray_t.max.min(t0.max(t1));
            if ray_t.max < ray_t.min {
                return false;
            }
        }
        true
    }

    pub const fn longest_axis(&self) -> usize {
        return if self.x.size() > self.y.size() {
            if self.x.size() > self.z.size() { 0 } else { 2 }
        } else {
            if self.y.size() > self.z.size() { 1 } else { 2 }
        };
    }
}

impl Index<usize> for Aabb {
    type Output = Interval;
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        match index {
            0 => &self.x,
            1 => &self.y,
            2 => &self.z,
            _ => panic!("index out of bounds"),
        }
    }
}

impl IndexMut<usize> for Aabb {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        match index {
            0 => &mut self.x,
            1 => &mut self.y,
            2 => &mut self.z,
            _ => panic!("index out of bounds"),
        }
    }
}

impl Add<Vec3> for Aabb {
    type Output = Self;

    fn add(self, rhs: Vec3) -> Self::Output {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl AddAssign<Vec3> for Aabb {
    fn add_assign(&mut self, rhs: Vec3) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl Sub<Vec3> for Aabb {
    type Output = Self;

    fn sub(self, rhs: Vec3) -> Self::Output {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl SubAssign<Vec3> for Aabb {
    fn sub_assign(&mut self, rhs: Vec3) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl Mul<Vec3> for Aabb {
    type Output = Self;

    fn mul(self, rhs: Vec3) -> Self::Output {
        Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
    }
}

impl MulAssign<Vec3> for Aabb {
    fn mul_assign(&mut self, rhs: Vec3) {
        *self = *self * rhs;
    }
}

impl Div<Vec3> for Aabb {
    type Output = Self;

    fn div(self, rhs: Vec3) -> Self::Output {
        Self::new(self.x / rhs.x, self.y / rhs.y, self.z / rhs.z)
    }
}

impl DivAssign<Vec3> for Aabb {
    fn div_assign(&mut self, rhs: Vec3) {
        *self = *self / rhs;
    }
}
