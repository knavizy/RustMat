use rustmat::Matrix;

fn main() {
    let a = Matrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
    let b = Matrix::from_vec(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
    let c = &a * &b;
    println!("{:?}", c);
}
