//! Turns the clock into a time budget for one move.
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Budget {
    /// Normal thinking time.
    pub optimum: Duration,
    /// Limit for positions where the choice is still unclear.
    pub maximum: Duration,
}

impl Budget {
    pub fn fixed(t: Duration) -> Budget {
        Budget { optimum: t, maximum: t }
    }

    /// `time` and `inc` in milliseconds, `ply` since the start of the game.
    pub fn from_clock(time: u64, inc: u64, movestogo: Option<u32>, ply: usize, overhead: u64) -> Budget {
        let left = time.saturating_sub(overhead).max(1) as f64;
        // Games that already lasted long tend to last a while longer, so never plan for too few.
        let expected = (48.0 - ply as f64 * 0.3).max(18.0);
        let moves = movestogo.map_or(expected, |m| (m.max(1) as f64).min(expected));
        let share = if moves <= 1.0 { 0.9 } else { 0.4 };
        let maximum_share = left * share;
        let base = (left + inc as f64 * (moves - 1.0)) / moves;
        // Early stops hand back roughly a fifth of the budget, so spend a little more up front.
        let optimum = (base * 1.2).min(maximum_share);
        let ms = |x: f64| Duration::from_secs_f64(x.max(1.0) / 1000.0);
        Budget { optimum: ms(optimum), maximum: ms((optimum * 2.5).min(maximum_share)) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgets_never_exceed_the_clock() {
        for time in [1, 50, 1000, 60_000, 5_400_000] {
            for inc in [0, 100, 30_000] {
                for mtg in [None, Some(1), Some(40)] {
                    for ply in [0, 60, 400] {
                        let b = Budget::from_clock(time, inc, mtg, ply, 30);
                        assert!(b.optimum <= b.maximum);
                        assert!(b.maximum.as_millis() as u64 <= time.saturating_sub(30).max(1), "{time} {inc} {mtg:?}");
                    }
                }
            }
        }
    }
}
