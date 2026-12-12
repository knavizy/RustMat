use rustmat::Matrix;

const SIZE: usize = 5;
const MAX_STEPS: usize = 50;

const GOAL: (usize, usize) = (4, 4);
const PIT: (usize, usize) = (2, 2);

struct GridWorld {
    row: usize,
    col: usize,
    steps: usize,
}

impl GridWorld {
    fn new() -> Self {
        Self {
            row: 0,
            col: 0,
            steps: 0,
        }
    }

    fn reset(&mut self) -> Matrix {
        self.row = 0;
        self.col = 0;
        self.steps = 0;
        self.state()
    }

    fn state(&self) -> Matrix {
        let mut data: Vec<f64> = vec![0.0; SIZE * SIZE];
        data[(self.row * SIZE) + self.col] = 1.0;
        Matrix::from_vec(1, SIZE * SIZE, data)
    }

    /// Take an action (0=up, 1=right, 2=down, 3=left).
    /// Returns (next state, reward, done).
    fn step(&mut self, action: usize) -> (Matrix, f64, bool) {
        let (dr, dc): (isize, isize) = match action {
            0 => (-1, 0), // up    = row - 1
            1 => (0, 1),  // right = col + 1
            2 => (1, 0),  // down  = row + 1
            3 => (0, -1), // left  = col - 1
            _ => panic!("step: invalid action {}", action),
        };
        let new_row = self.row as isize + dr;
        let new_col = self.col as isize + dc;
        if new_row >= 0 && new_row < SIZE as isize && new_col >= 0 && new_col < SIZE as isize {
            self.row = new_row as usize;
            self.col = new_col as usize;
        }
        self.steps += 1;

        let (reward, done): (f64, bool) = match (self.row, self.col) {
            GOAL => (1.0, true),
            PIT => (-1.0, true),
            _ if self.steps == MAX_STEPS => (-0.01, true),
            _ => (-0.01, false),
        };

        (self.state(), reward, done)
    }
}

fn main() {
    let mut env = GridWorld::new();
    let episodes = 1000;
    let mut total_reward = 0.0;
    let mut goals = 0;

    for _ in 0..episodes {
        env.reset();
        loop {
            let action = rand::random_range(0..4);
            let (_state, reward, done) = env.step(action);
            // add reward to total_reward; if done: count goals when reward == 1.0, then break
            total_reward += reward;
            if done {
                if reward == 1.0 {
                    goals += 1;
                }
                break;
            }
        }
    }
    // print average reward per episode, and goal rate in %
    println!(
        "Average reward per episode: {}",
        total_reward / episodes as f64
    );
    println!("Goal rate: {}", (goals as f64 / episodes as f64));
}
