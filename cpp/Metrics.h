#pragma once

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

// Distances scikit-learn's DistanceMetric computes (its ball tree, and the
// brute-force search through it), shared by the neighbour models
// (Neighbors.cpp) and KernelDensity (Probabilistic.cpp). From 0.22: Bray-
// Curtis, Canberra, Hamming, the boolean metrics, and Minkowski's weights
// "w" and p below 1. Each repeats DistanceMetric's loop, term by term.

#include <cmath>
#include <cstddef>
#include <string>

namespace learnkit {
namespace metrics {

enum class Ratio {
  None,
  BrayCurtis,
  Canberra,
  Hamming,
  // Boolean: a value is true when it isn't 0 (NaN too), as DistanceMetric
  // and numpy's astype(bool) read it.
  Jaccard,
  Dice,
  RogersTanimoto,
  RussellRao,
  SokalMichener,
  SokalSneath,
  Yule,  // scipy's (brute force only)
};

// The kind a metric name stands for, None when it is none of these.
inline Ratio ratioOf(const std::string& name) {
  if (name == "braycurtis") return Ratio::BrayCurtis;
  if (name == "canberra") return Ratio::Canberra;
  if (name == "hamming") return Ratio::Hamming;
  if (name == "jaccard") return Ratio::Jaccard;
  if (name == "dice") return Ratio::Dice;
  if (name == "rogerstanimoto") return Ratio::RogersTanimoto;
  if (name == "russellrao") return Ratio::RussellRao;
  if (name == "sokalmichener") return Ratio::SokalMichener;
  if (name == "sokalsneath") return Ratio::SokalSneath;
  if (name == "yule") return Ratio::Yule;
  return Ratio::None;
}

// The distance between x and y, n values each.
inline double ratioDistance(Ratio kind, const double* x, const double* y, size_t n) {
  switch (kind) {
    case Ratio::None:
      return 0;
    case Ratio::BrayCurtis: {
      // sum|x - y| / sum(|x| + |y|), 0 when both are 0 (scipy divides by
      // sum|x + y|, but scikit-learn's searches all take this one).
      double num = 0, denom = 0;
      for (size_t j = 0; j < n; ++j) {
        num += std::fabs(x[j] - y[j]);
        denom += std::fabs(x[j]) + std::fabs(y[j]);
      }
      return denom > 0 ? num / denom : 0.0;
    }
    case Ratio::Canberra: {
      double d = 0;
      for (size_t j = 0; j < n; ++j) {
        const double denom = std::fabs(x[j]) + std::fabs(y[j]);
        if (denom > 0) d += std::fabs(x[j] - y[j]) / denom;
      }
      return d;
    }
    case Ratio::Hamming: {
      size_t unequal = 0;
      for (size_t j = 0; j < n; ++j) unequal += x[j] != y[j];
      return static_cast<double>(unequal) / static_cast<double>(n);
    }
    default:
      break;
  }
  // The boolean metrics: counts of the four pairings.
  double tt = 0, tf = 0, ft = 0, ff = 0;
  for (size_t j = 0; j < n; ++j) {
    const bool a = x[j] != 0, b = y[j] != 0;  // NaN != 0
    if (a && b) {
      tt += 1;
    } else if (a) {
      tf += 1;
    } else if (b) {
      ft += 1;
    } else {
      ff += 1;
    }
  }
  const double neq = tf + ft, size = static_cast<double>(n);
  switch (kind) {
    case Ratio::Jaccard:
      return tt + neq == 0 ? 0.0 : neq / (tt + neq);
    case Ratio::Dice:
      return neq / (2.0 * tt + neq);
    case Ratio::RogersTanimoto:
    case Ratio::SokalMichener:
      return (2.0 * neq) / (size + neq);
    case Ratio::RussellRao:
      return (size - tt) * 1.0 / size;
    case Ratio::SokalSneath:
      return neq / (0.5 * tt + neq);
    case Ratio::Yule: {
      const double half = tf * ft;
      return half == 0 ? 0.0 : 2.0 * half / (tt * ff + half);
    }
    default:
      return 0;
  }
}

// Minkowski's reduced distance: sum of w_j |x_j - y_j|^p (w empty: 1).
inline double minkowskiReduced(const double* x, const double* y, size_t n, double p, const double* w) {
  double d = 0;
  for (size_t j = 0; j < n; ++j) {
    const double t = std::pow(std::fabs(x[j] - y[j]), p);
    d += w ? w[j] * t : t;
  }
  return d;
}

}  // namespace metrics
}  // namespace learnkit
