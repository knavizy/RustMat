use rand::rngs::StdRng;
use rand::{Rng, RngExt, SeedableRng};
use std::ops::{Add, Mul, Sub};

#[derive(Debug, Clone)]
pub struct Matrix {
    row: usize,
    col: usize,
    data: Vec<f64>,
}

impl Add<&Matrix> for &Matrix {
    type Output = Matrix;

    fn add(self, rhs: &Matrix) -> Matrix {
        self.add(rhs)
    }
}

impl Sub<&Matrix> for &Matrix {
    type Output = Matrix;

    fn sub(self, rhs: &Matrix) -> Matrix {
        self.sub(rhs)
    }
}

impl Mul<&Matrix> for &Matrix {
    type Output = Matrix;

    fn mul(self, rhs: &Matrix) -> Matrix {
        self.mat_mul(rhs)
    }
}

impl Mul<f64> for &Matrix {
    type Output = Matrix;

    fn mul(self, rhs: f64) -> Matrix {
        self.scale(rhs)
    }
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            row: rows,
            col: cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// A rows x cols matrix with values drawn uniformly from [-scale, scale].
    /// Different values on every run. Use for real training.
    pub fn random(rows: usize, cols: usize, scale: f64) -> Self {
        Self::random_with(rows, cols, scale, &mut rand::rng())
    }

    /// Same as `random`, but the same seed always gives the same matrix.
    /// Use for tests and for debugging a network run by run.
    pub fn random_seeded(rows: usize, cols: usize, scale: f64, seed: u64) -> Self {
        Self::random_with(rows, cols, scale, &mut StdRng::seed_from_u64(seed))
    }

    fn random_with<R: Rng + ?Sized>(rows: usize, cols: usize, scale: f64, rng: &mut R) -> Self {
        assert!(scale >= 0.0, "random: scale must be >= 0, got {}", scale);
        let data: Vec<f64> = (0..rows * cols)
            .map(|_| rng.random_range(-scale..=scale))
            .collect();
        Matrix::from_vec(rows, cols, data)
    }

    pub fn from_vec(rows: usize, cols: usize, input: Vec<f64>) -> Self {
        assert!(
            rows * cols == input.len(),
            "from_vec: expected {} elements for a {}x{} matrix, got {}",
            rows * cols,
            rows,
            cols,
            input.len()
        );
        Self {
            row: rows,
            col: cols,
            data: input,
        }
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        assert!(i < self.row && j < self.col, "matrix index out of bounds");
        self.data[(i * self.col) + j]
    }

    /// Sums all rows into one 1 x cols row. Column j of the result is the sum
    /// of column j over every row. This is the backward pass of add_row:
    /// db = dZ.sum_rows()
    pub fn sum_rows(&self) -> Matrix {
        let mut data = vec![0.0; self.col];
        for (id, x) in self.data.iter().enumerate() {
            data[id % self.col] += x;
        }
        Matrix::from_vec(1, self.col, data)
    }

    pub fn add_row(&self, row: &Matrix) -> Matrix {
        assert!(
            row.row == 1 && row.col == self.col,
            "add_row: expected 1x{} row, got {}x{}.",
            self.col,
            row.row,
            row.col
        );
        let data: Vec<f64> = self
            .data
            .iter()
            .enumerate()
            .map(|(id, x)| x + row.data[id % self.col])
            .collect();
        Matrix::from_vec(self.row, self.col, data)
    }

    pub fn mat_mul(&self, other: &Matrix) -> Matrix {
        assert!(
            self.col == other.row,
            "mat_mul: shape mismatch {}x{} * {}x{} (inner dimensions {} != {})",
            self.row,
            self.col,
            other.row,
            other.col,
            self.col,
            other.row
        );
        let m = self.row;
        let n = self.col;
        let p = other.col;
        let mut c: Vec<f64> = vec![0.0; m * p];
        for i in 0..m {
            for j in 0..p {
                let mut sum: f64 = 0.0;
                for k in 0..n {
                    sum += self.data[(i * n) + k] * other.data[(k * p) + j];
                }
                c[(i * p) + j] = sum;
            }
        }
        Matrix::from_vec(m, p, c)
    }

    pub fn transpose(&self) -> Matrix {
        let mut data = vec![0.0; self.row * self.col];
        for i in 0..self.row {
            for j in 0..self.col {
                data[(j * self.row) + i] = self.data[(i * self.col) + j];
            }
        }
        Matrix::from_vec(self.col, self.row, data)
    }

    pub fn add(&self, other: &Matrix) -> Matrix {
        assert!(
            self.row == other.row && self.col == other.col,
            "add: shape mismatch {}x{} + {}x{}",
            self.row,
            self.col,
            other.row,
            other.col,
        );
        let data: Vec<f64> = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a + b)
            .collect();
        Matrix::from_vec(self.row, self.col, data)
    }

    pub fn sub(&self, other: &Matrix) -> Matrix {
        assert!(
            self.row == other.row && self.col == other.col,
            "sub: shape mismatch {}x{} - {}x{}",
            self.row,
            self.col,
            other.row,
            other.col,
        );
        let data: Vec<f64> = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a - b)
            .collect();
        Matrix::from_vec(self.row, self.col, data)
    }

    pub fn hadamard(&self, other: &Matrix) -> Matrix {
        assert!(
            self.row == other.row && self.col == other.col,
            "hadamard: shape mismatch {}x{} vs {}x{}",
            self.row,
            self.col,
            other.row,
            other.col,
        );
        let data: Vec<f64> = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| a * b)
            .collect();
        Matrix::from_vec(self.row, self.col, data)
    }

    pub fn scale(&self, s: f64) -> Matrix {
        let data: Vec<f64> = self.data.iter().map(|x| x * s).collect();
        Matrix::from_vec(self.row, self.col, data)
    }

    pub fn softmax_rows(&self) -> Matrix {
        let mut data = vec![0.0; self.row * self.col];
        for i in 0..self.row {
            let row = &self.data[i * self.col..(i + 1) * self.col];
            let max_val: f64 = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum: f64 = 0.0;

            for j in 0..self.col {
                data[(i * self.col) + j] = (row[j] - max_val).exp();
                sum += data[(i * self.col) + j];
            }

            let sum = 1.0 / sum;
            for j in 0..self.col {
                data[(i * self.col) + j] = data[(i * self.col) + j] * sum;
            }
        }
        Matrix::from_vec(self.row, self.col, data)
    }

    pub fn rows(&self) -> usize {
        self.row
    }

    pub fn cols(&self) -> usize {
        self.col
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    pub fn map<F>(&self, f: F) -> Matrix
    where
        F: Fn(f64) -> f64,
    {
        let data: Vec<f64> = self.data.iter().map(|&x| f(x)).collect();
        Matrix::from_vec(self.row, self.col, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mat_mul_2x2() {
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
        let c = a.mat_mul(&b);
        assert_eq!(c.data(), &[19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn mat_mul_non_square() {
        // 2x3 * 3x2 = 2x2
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = Matrix::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        let c = a.mat_mul(&b);
        assert_eq!(c.rows(), 2);
        assert_eq!(c.cols(), 2);
        assert_eq!(c.data(), &[58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn zeros_has_right_shape() {
        let z = Matrix::zeros(3, 4);
        assert_eq!(z.rows(), 3);
        assert_eq!(z.cols(), 4);
        assert_eq!(z.data().len(), 12);
        assert!(z.data().iter().all(|&x| x == 0.0));
    }

    #[test]
    fn get_reads_row_major() {
        let m = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(m.get(0, 2), 3.0);
        assert_eq!(m.get(1, 0), 4.0);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn get_rejects_bad_column() {
        // index 0*3 + 3 = 3 is inside data, but column 3 does not exist
        let m = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        m.get(0, 3);
    }

    #[test]
    #[should_panic(expected = "expected 4 elements")]
    fn from_vec_rejects_wrong_length() {
        Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    #[should_panic(expected = "mat_mul: shape mismatch")]
    fn mat_mul_rejects_bad_shapes() {
        let a = Matrix::zeros(2, 3);
        let b = Matrix::zeros(2, 2);
        a.mat_mul(&b);
    }

    #[test]
    fn transpose_non_square() {
        // | 1 2 3 |      | 1 4 |
        // | 4 5 6 |  ->  | 2 5 |
        //                | 3 6 |
        let m = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let t = m.transpose();
        assert_eq!(t.rows(), 3);
        assert_eq!(t.cols(), 2);
        assert_eq!(t.data(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn transpose_3x3() {
        let m = Matrix::from_vec(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let t = m.transpose();
        assert_eq!(t.data(), &[1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0]);
    }

    #[test]
    fn add_sub_hadamard_scale() {
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
        assert_eq!(a.add(&b).data(), &[6.0, 8.0, 10.0, 12.0]);
        assert_eq!(b.sub(&a).data(), &[4.0, 4.0, 4.0, 4.0]);
        assert_eq!(a.hadamard(&b).data(), &[5.0, 12.0, 21.0, 32.0]);
        assert_eq!(a.scale(2.0).data(), &[2.0, 4.0, 6.0, 8.0]);
    }

    #[test]
    #[should_panic(expected = "add: shape mismatch")]
    fn add_rejects_bad_shapes() {
        let a = Matrix::zeros(1, 2);
        let b = Matrix::zeros(2, 5);
        a.add(&b);
    }

    #[test]
    #[should_panic(expected = "hadamard: shape mismatch")]
    fn hadamard_rejects_bad_shapes() {
        let a = Matrix::zeros(2, 3);
        let b = Matrix::zeros(3, 2);
        a.hadamard(&b);
    }

    /// Checks that two slices are equal within a small tolerance.
    /// Use this instead of assert_eq! when results come from exp, division, etc.
    fn assert_close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len(), "length differs");
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() < 1e-9,
                "index {}: got {}, expected {}",
                i,
                a,
                e
            );
        }
    }

    #[test]
    fn map_relu() {
        let m = Matrix::from_vec(2, 2, vec![-2.0, -0.5, 0.0, 3.0]);
        let r = m.map(|x| x.max(0.0));
        assert_eq!(r.rows(), 2);
        assert_eq!(r.cols(), 2);
        assert_eq!(r.data(), &[0.0, 0.0, 0.0, 3.0]);
    }

    #[test]
    fn map_sigmoid() {
        let m = Matrix::from_vec(1, 3, vec![0.0, 2.0, -2.0]);
        let s = m.map(|x| 1.0 / (1.0 + (-x).exp()));
        assert_close(s.data(), &[0.5, 0.8807970779778823, 0.11920292202211755]);
    }

    #[test]
    fn map_can_capture_variables() {
        // closures can use variables from the surrounding code
        let lr = 0.1;
        let m = Matrix::from_vec(1, 2, vec![10.0, 20.0]);
        assert_close(m.map(|x| x * lr).data(), &[1.0, 2.0]);
    }

    #[test]
    fn add_row_broadcasts_bias() {
        let m = Matrix::from_vec(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = Matrix::from_vec(1, 2, vec![10.0, 20.0]);
        let r = m.add_row(&b);
        assert_eq!(r.rows(), 3);
        assert_eq!(r.cols(), 2);
        assert_eq!(r.data(), &[11.0, 22.0, 13.0, 24.0, 15.0, 26.0]);
    }

    #[test]
    #[should_panic(expected = "add_row: expected 1x2 row")]
    fn add_row_rejects_wrong_shape() {
        let m = Matrix::zeros(3, 2);
        let b = Matrix::zeros(1, 3);
        m.add_row(&b);
    }

    #[test]
    fn mul_scalar_operator() {
        let m = Matrix::from_vec(1, 3, vec![1.0, 2.0, 3.0]);
        assert_eq!((&m * 0.5).data(), &[0.5, 1.0, 1.5]);
    }

    #[test]
    fn operators_match_methods() {
        let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
        let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
        assert_eq!((&a * &b).data(), a.mat_mul(&b).data());
        assert_eq!((&a + &b).data(), a.add(&b).data());
        assert_eq!((&b - &a).data(), b.sub(&a).data());
        // a and b are only borrowed, so they are still usable here
        assert_eq!(a.data(), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn operators_chain() {
        // z = x * w + b, written like the math
        let x = Matrix::from_vec(1, 2, vec![1.0, 2.0]);
        let w = Matrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, 1.0]);
        let b = Matrix::from_vec(1, 2, vec![10.0, 20.0]);
        let z = &(&x * &w) + &b;
        assert_eq!(z.data(), &[11.0, 22.0]);
    }

    #[test]
    fn sum_rows_adds_each_column() {
        let m = Matrix::from_vec(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let s = m.sum_rows();
        assert_eq!(s.rows(), 1);
        assert_eq!(s.cols(), 2);
        assert_eq!(s.data(), &[9.0, 12.0]);
    }

    #[test]
    fn random_has_right_shape_and_range() {
        let m = Matrix::random(4, 5, 0.5);
        assert_eq!(m.rows(), 4);
        assert_eq!(m.cols(), 5);
        assert!(m.data().iter().all(|&x| (-0.5..=0.5).contains(&x)));
        // 20 values that are all equal would mean the generator is broken
        assert!(m.data().iter().any(|&x| x != m.data()[0]));
    }

    #[test]
    fn random_seeded_is_reproducible() {
        let a = Matrix::random_seeded(3, 3, 1.0, 42);
        let b = Matrix::random_seeded(3, 3, 1.0, 42);
        let c = Matrix::random_seeded(3, 3, 1.0, 7);
        assert_eq!(a.data(), b.data());
        assert_ne!(a.data(), c.data());
    }

    #[test]
    fn softmax_rows_known_values() {
        // Each row is normalized on its own:
        // row 0: [1, 2, 3]  -> reference values from Python's math.exp
        // row 1: [0, ln 3]  -> e^0 = 1, e^ln3 = 3, so [1/4, 3/4]
        let m = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0]);
        let s = m.softmax_rows();
        assert_eq!(s.rows(), 2);
        assert_eq!(s.cols(), 3);
        assert_close(
            s.data(),
            &[
                0.09003057317038046,
                0.24472847105479764,
                0.6652409557748218,
                1.0 / 3.0,
                1.0 / 3.0,
                1.0 / 3.0,
            ],
        );

        let m = Matrix::from_vec(1, 2, vec![0.0, 3.0_f64.ln()]);
        assert_close(m.softmax_rows().data(), &[0.25, 0.75]);
    }

    #[test]
    fn softmax_rows_each_row_sums_to_one() {
        let m = Matrix::random_seeded(4, 5, 10.0, 1);
        let s = m.softmax_rows();
        for i in 0..s.rows() {
            let row = &s.data()[i * s.cols()..(i + 1) * s.cols()];
            let sum: f64 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-9, "row {} sums to {}", i, sum);
            assert!(row.iter().all(|&p| p > 0.0 && p < 1.0));
        }
    }

    #[test]
    fn softmax_rows_handles_large_values() {
        // e^1000 overflows to infinity, and inf / inf = NaN.
        // Subtracting the row max first keeps this finite, and softmax
        // ignores a constant shift, so the answer equals softmax([1, 2, 3]).
        let big = Matrix::from_vec(1, 3, vec![1000.0, 1001.0, 1002.0]);
        let small = Matrix::from_vec(1, 3, vec![1.0, 2.0, 3.0]);
        let s = big.softmax_rows();
        assert!(s.data().iter().all(|p| p.is_finite()));
        assert_close(s.data(), small.softmax_rows().data());
    }
}
