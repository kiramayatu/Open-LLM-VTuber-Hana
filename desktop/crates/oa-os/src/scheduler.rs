//! Lightweight cron & interval scheduler for Phase 3 screen reading.
//! Supports simple minute intervals AND standard 5-field cron expressions (`min hour dom mon dow`).

use chrono::{DateTime, Datelike, Local, Timelike};

fn field_matches(expr: &str, value: u32) -> bool {
    let trimmed = expr.trim();
    if trimmed == "*" {
        return true;
    }
    for part in trimmed.split(',') {
        let p = part.trim();
        if let Some(step_str) = p.strip_prefix("*/") {
            if let Ok(step) = step_str.parse::<u32>() {
                if step > 0 && value % step == 0 {
                    return true;
                }
            }
        } else if let Some((start_s, end_s)) = p.split_once('-') {
            if let (Ok(start), Ok(end)) = (start_s.parse::<u32>(), end_s.parse::<u32>()) {
                if value >= start && value <= end {
                    return true;
                }
            }
        } else if let Ok(exact) = p.parse::<u32>() {
            if value == exact {
                return true;
            }
        }
    }
    false
}

/// Evaluate a standard 5-field cron expression (`minute hour day month weekday`) against `now`.
pub fn cron_matches(cron_expr: &str, now: DateTime<Local>) -> bool {
    let fields: Vec<&str> = cron_expr.split_whitespace().collect();
    if fields.len() != 5 {
        return false;
    }
    let dow = now.weekday().num_days_from_sunday(); // 0 = Sunday .. 6 = Saturday
    field_matches(fields[0], now.minute())
        && field_matches(fields[1], now.hour())
        && field_matches(fields[2], now.day())
        && field_matches(fields[3], now.month())
        && field_matches(fields[4], dow)
}

/// Return `true` if a scheduled screen read is due at `now`.
pub fn is_screen_read_due(
    enabled: bool,
    interval_minutes: u32,
    cron_expression: &str,
    now: DateTime<Local>,
    last_run: Option<DateTime<Local>>,
) -> bool {
    if !enabled {
        return false;
    }
    let cron = cron_expression.trim();
    if !cron.is_empty() {
        // Avoid firing twice in the same minute.
        if let Some(prev) = last_run {
            if prev.year() == now.year()
                && prev.ordinal() == now.ordinal()
                && prev.hour() == now.hour()
                && prev.minute() == now.minute()
            {
                return false;
            }
        }
        return cron_matches(cron, now);
    }

    let mins = i64::from(interval_minutes.max(1));
    match last_run {
        None => true,
        Some(prev) => (now - prev).num_minutes() >= mins,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn cron_expression_matches_step_and_ranges() {
        let dt = Local.with_ymd_and_hms(2026, 12, 2, 14, 30, 0).unwrap(); // Wed (dow=3)
        assert!(cron_matches("*/15 9-17 * * 1-5", dt));
        assert!(!cron_matches("*/15 9-12 * * 1-5", dt));
        assert!(!cron_matches("0,15,45 * * * *", dt));
        assert!(cron_matches("0,30 * * * *", dt));
    }

    #[test]
    fn disabled_schedule_never_fires() {
        let dt = Local.with_ymd_and_hms(2026, 12, 2, 14, 30, 0).unwrap();
        assert!(!is_screen_read_due(false, 5, "*/5 * * * *", dt, None));
        assert!(is_screen_read_due(true, 15, "", dt, None));
        assert!(!is_screen_read_due(true, 15, "", dt, Some(dt)));
    }
}

