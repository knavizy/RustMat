use rustmat::Matrix;
use std::hint::black_box;
use std::time::Instant;

/// Times `f` several times and returns the median in milliseconds.
fn time_ms<F: Fn() -> Matrix>(f: F, runs: usize) -> f64 {
    black_box(f()); // warm-up: the first run pays extra startup costs
    let mut times: Vec<f64> = (0..runs)
        .map(|_| {
            let start = Instant::now();
            black_box(f()); // stops the compiler from deleting unused work
            start.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    times.sort_by(|x, y| x.partial_cmp(y).unwrap());
    times[runs / 2]
}

fn main() {
    for n in [64, 128, 256, 512, 1024] {
        let a = Matrix::random_seeded(n, n, 1.0, 1);
        let b = Matrix::random_seeded(n, n, 1.0, 2);
        let ms = time_ms(|| a.mat_mul(&b), 5);
        let gflops = 2.0 * (n as f64).powi(3) / (ms / 1000.0) / 1e9;
        println!("{n:>5}x{n:<5} {ms:>9.2} ms  {gflops:>6.2} GFLOP/s");
    }
}
