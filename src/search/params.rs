use crate::nn::FillHistory;

/// Search parameters. Defaults follow lc0's tuned values.
#[derive(Clone, Debug)]
pub struct Params {
    pub cpuct: f32,
    pub cpuct_base: f32,
    pub cpuct_factor: f32,
    /// Unvisited moves are assumed this much worse than their parent (scaled by the square root
    /// of the policy already visited).
    pub fpu_reduction: f32,
    /// Absolute first-play value at the root, if set.
    pub fpu_root: Option<f32>,
    pub policy_temperature: f32,
    /// Score of a draw for the side to move at the root, in [-1, 1].
    pub draw_score: f32,
    /// Treat the first repetition inside the search tree as a draw.
    pub two_fold_draws: bool,
    pub moves_left_max_effect: f32,
    pub moves_left_threshold: f32,
    pub moves_left_slope: f32,
    pub moves_left_scaled: f32,
    pub moves_left_quadratic: f32,
    pub noise_epsilon: f32,
    pub noise_alpha: f32,
    pub fill_history: FillHistory,
    /// Positions per network batch; 0 uses the backend's preference.
    pub minibatch: usize,
    pub threads: usize,
    /// A batch is sent off after one collision per this many tree visits. Fuller batches are
    /// faster but push visits onto weak moves. In matches, 2 and 6 lost about 300 and 250 Elo
    /// against 64, and 256 lost about 80.
    pub collision_divisor: usize,
    /// Batches hold at most 16 plus one position per this many tree visits; 32 lost about 115
    /// Elo against 8.
    pub batch_divisor: usize,
    /// Stop once no other move can catch up in the remaining time.
    pub smart_pruning: bool,
    pub multipv: usize,
    pub move_overhead_ms: u64,
    pub ram_limit_mb: usize,
    /// Move temperature in match play; 0 always plays the best move.
    pub temperature: f32,
    pub temperature_moves: usize,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            cpuct: 1.745,
            cpuct_base: 38739.0,
            cpuct_factor: 3.894,
            fpu_reduction: 0.33,
            fpu_root: None,
            policy_temperature: 1.359,
            draw_score: 0.0,
            two_fold_draws: true,
            moves_left_max_effect: 0.0345,
            moves_left_threshold: 0.8,
            moves_left_slope: 0.0027,
            moves_left_scaled: 1.6521,
            moves_left_quadratic: -0.6521,
            noise_epsilon: 0.0,
            noise_alpha: 0.3,
            fill_history: FillHistory::FenOnly,
            minibatch: 0,
            threads: 2,
            collision_divisor: 64,
            batch_divisor: 8,
            smart_pruning: true,
            multipv: 1,
            move_overhead_ms: 100,
            ram_limit_mb: 0,
            temperature: 0.0,
            temperature_moves: 0,
        }
    }
}
