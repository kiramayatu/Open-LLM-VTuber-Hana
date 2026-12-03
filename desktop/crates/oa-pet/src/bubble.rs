//! Interactive floating bubble chat state anchored above the desktop companion.

use chrono::Utc;
use serde::{Deserialize, Serialize};

const MAX_BUBBLE_MESSAGES: usize = 50;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BubbleRole {
    User,
    Assistant,
    Reminder,
    System,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct BubbleMessage {
    pub role: BubbleRole,
    pub text: String,
    pub timestamp: String,
    #[serde(default)]
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct BubbleState {
    pub open: bool,
    pub pinned: bool,
    pub messages: Vec<BubbleMessage>,
    pub streaming_text: String,
    pub auto_dismiss_secs: u32,
    pub dismiss_remaining_secs: f32,
}

impl Default for BubbleState {
    fn default() -> Self {
        Self {
            open: false,
            pinned: false,
            messages: Vec::new(),
            streaming_text: String::new(),
            auto_dismiss_secs: 0,
            dismiss_remaining_secs: 0.0,
        }
    }
}

impl BubbleState {
    fn push_bounded(&mut self, msg: BubbleMessage) {
        self.messages.push(msg);
        if self.messages.len() > MAX_BUBBLE_MESSAGES {
            let overflow = self.messages.len() - MAX_BUBBLE_MESSAGES;
            self.messages.drain(0..overflow);
        }
    }

    fn reset_dismiss_timer(&mut self) {
        self.dismiss_remaining_secs = self.auto_dismiss_secs as f32;
    }

    pub fn open(&mut self) {
        self.open = true;
        self.reset_dismiss_timer();
    }

    pub fn close(&mut self) {
        self.open = false;
    }

    pub fn toggle(&mut self) {
        if self.open {
            self.close();
        } else {
            self.open();
        }
    }

    pub fn push_user(&mut self, text: impl Into<String>) {
        let trimmed = text.into().trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        self.open = true;
        self.push_bounded(BubbleMessage {
            role: BubbleRole::User,
            text: trimmed,
            timestamp: Utc::now().to_rfc3339(),
            source: "desktop".to_string(),
        });
        self.reset_dismiss_timer();
    }

    pub fn append_stream(&mut self, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        self.open = true;
        self.streaming_text.push_str(chunk);
        self.reset_dismiss_timer();
    }

    pub fn commit_stream(&mut self) {
        let trimmed = self.streaming_text.trim().to_string();
        self.streaming_text.clear();
        if !trimmed.is_empty() {
            self.push_bounded(BubbleMessage {
                role: BubbleRole::Assistant,
                text: trimmed,
                timestamp: Utc::now().to_rfc3339(),
                source: "assistant".to_string(),
            });
        }
        self.reset_dismiss_timer();
    }

    pub fn push_proactive_reminder(
        &mut self,
        text: impl Into<String>,
        source: impl Into<String>,
        auto_open: bool,
    ) {
        let trimmed = text.into().trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        if auto_open {
            self.open = true;
        }
        self.push_bounded(BubbleMessage {
            role: BubbleRole::Reminder,
            text: trimmed,
            timestamp: Utc::now().to_rfc3339(),
            source: source.into(),
        });
        self.reset_dismiss_timer();
    }

    pub fn reset(&mut self) {
        self.messages.clear();
        self.streaming_text.clear();
    }

    pub fn tick(&mut self, dt_secs: f32) {
        if !self.open || self.pinned || self.auto_dismiss_secs == 0 || !self.streaming_text.is_empty() {
            return;
        }
        self.dismiss_remaining_secs -= dt_secs.max(0.0);
        if self.dismiss_remaining_secs <= 0.0 {
            self.open = false;
            self.dismiss_remaining_secs = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bubble_streams_commits_and_auto_dismisses() {
        let mut b = BubbleState {
            auto_dismiss_secs: 5,
            ..Default::default()
        };
        b.push_user("Hi Hana!");
        assert!(b.open);
        assert_eq!(b.messages.len(), 1);

        b.append_stream("Hello ");
        b.append_stream("Kira!");
        b.tick(10.0); // must not dismiss while streaming
        assert!(b.open);

        b.commit_stream();
        assert_eq!(b.messages.len(), 2);
        assert_eq!(b.messages[1].text, "Hello Kira!");

        b.tick(6.0);
        assert!(!b.open);
    }

    #[test]
    fn proactive_reminder_opens_bubble() {
        let mut b = BubbleState::default();
        b.push_proactive_reminder("Meeting in 15 min", "google_calendar", true);
        assert!(b.open);
        assert_eq!(b.messages[0].role, BubbleRole::Reminder);
    }
}

