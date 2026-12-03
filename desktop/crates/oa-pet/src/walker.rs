//! Desktop pet walking physics & behavior state machine.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PetAction {
    Idle,
    WalkLeft,
    WalkRight,
    Sit,
    Sleep,
    Dragged,
    Talking,
    Happy,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct WorkArea {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Default for WorkArea {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1040.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct WalkerState {
    pub x: f32,
    pub y: f32,
    pub pet_width: f32,
    pub pet_height: f32,
    pub action: PetAction,
    pub facing_right: bool,
    pub walk_enabled: bool,
    pub walk_speed: f32,
    pub pause_on_hover: bool,
    pub state_timer_secs: f32,
    pub idle_elapsed_secs: f32,
    pub vy: f32,
    rng_state: u64,
}

impl WalkerState {
    pub fn new(work_area: WorkArea, pet_width: f32, pet_height: f32) -> Self {
        let floor_y = (work_area.y + work_area.height - pet_height).max(work_area.y);
        let start_x = (work_area.x + work_area.width - pet_width - 80.0).max(work_area.x);
        Self {
            x: start_x,
            y: floor_y,
            pet_width,
            pet_height,
            action: PetAction::Idle,
            facing_right: false,
            walk_enabled: true,
            walk_speed: 55.0,
            pause_on_hover: true,
            state_timer_secs: 3.0,
            idle_elapsed_secs: 0.0,
            vy: 0.0,
            rng_state: 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_unit(&mut self) -> f32 {
        // Lightweight xorshift64* PRNG (no external crate needed).
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn begin_drag(&mut self) {
        self.action = PetAction::Dragged;
        self.vy = 0.0;
        self.idle_elapsed_secs = 0.0;
    }

    pub fn drag_to(&mut self, x: f32, y: f32, work_area: WorkArea) {
        self.x = x;
        self.y = y;
        self.clamp_to_work_area(work_area);
    }

    pub fn end_drag(&mut self) {
        if self.action == PetAction::Dragged {
            self.action = PetAction::Idle;
            self.state_timer_secs = 2.0;
            self.vy = 0.0;
        }
    }

    pub fn set_talking(&mut self, talking: bool) {
        if talking {
            self.action = PetAction::Talking;
            self.idle_elapsed_secs = 0.0;
        } else if self.action == PetAction::Talking {
            self.action = PetAction::Idle;
            self.state_timer_secs = 2.5;
        }
    }

    pub fn trigger_happy(&mut self) {
        self.action = PetAction::Happy;
        self.state_timer_secs = 2.2;
        self.idle_elapsed_secs = 0.0;
    }

    pub fn clamp_to_work_area(&mut self, work_area: WorkArea) {
        let min_x = work_area.x;
        let max_x = (work_area.x + work_area.width - self.pet_width).max(min_x);
        let min_y = work_area.y;
        let max_y = (work_area.y + work_area.height - self.pet_height).max(min_y);
        self.x = self.x.clamp(min_x, max_x);
        self.y = self.y.clamp(min_y, max_y);
    }

    /// Advance the walker simulation by `dt_secs`.
    pub fn tick(&mut self, dt_secs: f32, work_area: WorkArea, hovered: bool) {
        let dt = dt_secs.clamp(0.0, 0.25);
        if self.action == PetAction::Dragged {
            self.clamp_to_work_area(work_area);
            return;
        }

        // Apply gravity back toward the taskbar/bottom floor if lifted above it.
        let floor_y = (work_area.y + work_area.height - self.pet_height).max(work_area.y);
        if self.y < floor_y - 0.5 {
            self.vy += 980.0 * dt;
            self.y = (self.y + self.vy * dt).min(floor_y);
            if (self.y - floor_y).abs() < 0.5 {
                self.y = floor_y;
                self.vy = 0.0;
            }
        } else {
            self.y = floor_y;
            self.vy = 0.0;
        }

        if self.action == PetAction::Talking {
            self.clamp_to_work_area(work_area);
            return;
        }

        if hovered && self.pause_on_hover {
            if matches!(self.action, PetAction::WalkLeft | PetAction::WalkRight) {
                self.action = PetAction::Idle;
            }
            self.idle_elapsed_secs = 0.0;
            self.clamp_to_work_area(work_area);
            return;
        }

        if !self.walk_enabled {
            if matches!(self.action, PetAction::WalkLeft | PetAction::WalkRight) {
                self.action = PetAction::Sit;
            }
            self.clamp_to_work_area(work_area);
            return;
        }

        let min_x = work_area.x;
        let max_x = (work_area.x + work_area.width - self.pet_width).max(min_x);

        match self.action {
            PetAction::WalkLeft => {
                self.facing_right = false;
                self.x -= self.walk_speed * dt;
                if self.x <= min_x {
                    self.x = min_x;
                    self.action = PetAction::WalkRight;
                    self.facing_right = true;
                }
            }
            PetAction::WalkRight => {
                self.facing_right = true;
                self.x += self.walk_speed * dt;
                if self.x >= max_x {
                    self.x = max_x;
                    self.action = PetAction::WalkLeft;
                    self.facing_right = false;
                }
            }
            PetAction::Idle | PetAction::Sit | PetAction::Sleep | PetAction::Happy => {
                self.idle_elapsed_secs += dt;
            }
            PetAction::Dragged | PetAction::Talking => {}
        }

        self.state_timer_secs -= dt;
        if self.state_timer_secs <= 0.0 {
            let roll = self.next_unit();
            let dur = 2.5 + self.next_unit() * 4.5;
            self.state_timer_secs = dur;
            if self.idle_elapsed_secs > 90.0 && roll < 0.35 {
                self.action = PetAction::Sleep;
            } else if roll < 0.32 {
                self.action = PetAction::WalkLeft;
                self.facing_right = false;
                self.idle_elapsed_secs = 0.0;
            } else if roll < 0.64 {
                self.action = PetAction::WalkRight;
                self.facing_right = true;
                self.idle_elapsed_secs = 0.0;
            } else if roll < 0.85 {
                self.action = PetAction::Idle;
            } else {
                self.action = PetAction::Sit;
            }
        }

        self.clamp_to_work_area(work_area);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walker_bounces_off_work_area_edges() {
        let area = WorkArea {
            x: 0.0,
            y: 0.0,
            width: 500.0,
            height: 400.0,
        };
        let mut w = WalkerState::new(area, 100.0, 100.0);
        w.x = 5.0;
        w.action = PetAction::WalkLeft;
        w.state_timer_secs = 10.0;
        w.tick(0.2, area, false);
        assert_eq!(w.x, 0.0);
        assert_eq!(w.action, PetAction::WalkRight);
        assert!(w.facing_right);
    }

    #[test]
    fn walker_pauses_on_hover_and_falls_to_floor_after_drag() {
        let area = WorkArea::default();
        let mut w = WalkerState::new(area, 120.0, 120.0);
        w.begin_drag();
        w.drag_to(300.0, 100.0, area);
        assert_eq!(w.action, PetAction::Dragged);
        assert_eq!(w.y, 100.0);

        w.end_drag();
        for _ in 0..40 {
            w.tick(0.05, area, false);
        }
        assert_eq!(w.y, area.height - 120.0);

        w.action = PetAction::WalkRight;
        w.tick(0.05, area, true);
        assert_eq!(w.action, PetAction::Idle);
    }
}

