//! Small statistics helpers the workspace crates share. Workspace-internal:
//! outside the semver promise.

/// The χ² quantile with `dof` degrees of freedom at the standard-normal
/// quantile `z` (`z = Φ⁻¹(p)` for the `p`-quantile), by the Wilson–Hilferty
/// cube-root normal approximation: `dof · (1 − a + z √a)³` with
/// `a = 2 / (9 dof)`. In the 0.5 % tails it is within 3 % of the exact
/// quantile at `dof = 10` and 1 % from `dof = 30`. The cube root is clamped
/// at zero, where a far lower tail at a tiny `dof` would turn it negative.
pub fn chi_square_quantile(z: f64, dof: f64) -> f64 {
    let a = 2.0 / (9.0 * dof);
    let cube_root = 1.0 - a + z * a.sqrt();
    dof * cube_root.max(0.0).powi(3)
}

/// The `q`-quantile (`q` in `[0, 1]`) of an ascending-sorted, non-empty
/// slice, interpolated linearly between the order statistics around the
/// fractional rank `q · (n − 1)`.
pub fn percentile_linear(sorted: &[f64], q: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let rank = q * (n as f64 - 1.0);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chi_square_quantile_is_near_the_exact_values() {
        // χ²(0.975; 100) = 129.561, χ²(0.025; 100) = 74.222.
        assert!((chi_square_quantile(1.959_963_985, 100.0) - 129.561).abs() < 0.05);
        assert!((chi_square_quantile(-1.959_963_985, 100.0) - 74.222).abs() < 0.05);
        // The clamp: a far lower tail at a tiny dof is zero, not negative.
        assert_eq!(chi_square_quantile(-10.0, 0.05), 0.0);
    }

    #[test]
    fn percentile_interpolates_between_order_statistics() {
        let v = [1.0, 2.0, 4.0, 8.0];
        assert_eq!(percentile_linear(&v, 0.0), 1.0);
        assert_eq!(percentile_linear(&v, 1.0), 8.0);
        assert_eq!(percentile_linear(&v, 0.5), 3.0);
        assert_eq!(percentile_linear(&[5.0], 0.9), 5.0);
    }
}
