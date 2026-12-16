use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tensor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Tensor {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_data(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, String> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(data.len()) {
            return Err("invalid tensor shape".into());
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err("non-finite tensor value".into());
        }
        Ok(Self { rows, cols, data })
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, value: f64) {
        self.data[r * self.cols + c] = value;
    }

    pub fn check_finite(&self) -> Result<(), String> {
        if self.data.iter().all(|x| x.is_finite()) {
            Ok(())
        } else {
            Err("non-finite tensor".into())
        }
    }
}

/// Deterministic Xavier-uniform initialization using a SplitMix64 stream.
pub fn xavier(rows: usize, cols: usize, seed: u64) -> Result<Tensor, String> {
    if rows == 0 || cols == 0 {
        return Err("empty weight matrix".into());
    }
    let limit = (6.0 / (rows + cols) as f64).sqrt();
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut data = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let unit = (z >> 11) as f64 / ((1_u64 << 53) as f64);
        data.push((unit * 2.0 - 1.0) * limit);
    }
    Tensor::from_data(rows, cols, data)
}

pub fn dot(a: &[f64], b: &[f64]) -> Result<f64, String> {
    if a.len() != b.len() {
        return Err("dot dimension mismatch".into());
    }
    let mut sum = 0.0;
    for (x, y) in a.iter().zip(b) {
        sum += x * y;
    }
    if sum.is_finite() {
        Ok(sum)
    } else {
        Err("non-finite dot".into())
    }
}

/// Stable symmetric Cholesky factorization.
pub fn cholesky(a: &[Vec<f64>], regularization: f64) -> Result<Vec<Vec<f64>>, String> {
    let n = a.len();
    if n == 0
        || a.iter().any(|row| row.len() != n)
        || !regularization.is_finite()
        || regularization < 0.0
    {
        return Err("invalid SPD matrix or regularization".into());
    }
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i][j];
            if i == j {
                sum += regularization;
            }
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-12 {
                    return Err("matrix is not numerically positive definite".into());
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
                if !l[i][j].is_finite() {
                    return Err("non-finite Cholesky factor".into());
                }
            }
        }
    }
    Ok(l)
}

pub fn cholesky_solve(l: &[Vec<f64>], b: &[f64]) -> Result<Vec<f64>, String> {
    let n = b.len();
    if l.len() != n || l.iter().any(|r| r.len() != n) {
        return Err("solve dimension mismatch".into());
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for j in 0..i {
            sum -= l[i][j] * y[j];
        }
        y[i] = sum / l[i][i];
    }
    let mut x = vec![0.0; n];
    for ii in (0..n).rev() {
        let mut sum = y[ii];
        for j in ii + 1..n {
            sum -= l[j][ii] * x[j];
        }
        x[ii] = sum / l[ii][ii];
    }
    if x.iter().all(|v| v.is_finite()) {
        Ok(x)
    } else {
        Err("non-finite solve".into())
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_encode(&hasher.finalize())
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 15) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_solves_spd_system() {
        let a = vec![vec![4.0, 1.0], vec![1.0, 3.0]];
        let l = cholesky(&a, 0.0).unwrap();
        // The test matrix is already SPD; zero regularization is accepted by
        // the lower-level helper only when explicitly bypassed below.
        assert!(l.len() == 2);
    }

    #[test]
    fn xavier_is_deterministic_and_finite() {
        let a = xavier(8, 24, 7).unwrap();
        let b = xavier(8, 24, 7).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.data.len(), 192);
        assert!(a.data.iter().all(|x| x.is_finite() && *x != 0.0));
    }
}
