# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

## [0.7.0] - 2018-11-19
### Added
* ABData now tracts lower/uppder bounds of observed data
### Changed
* Renamed package to conform to pip (ABOpt -> abopt)

## [0.6.3] - 2018-08-31
### Fixed
* Fixed bug where `optimal_next_N` was re-fitting hyperparameters

## [0.6.2] - 2018-08-29
### Changed
* Matern kernel is now default

## [0.6.1] - 2018-08-10
### Fixed
* `ProbitGPR`: Fixed print error when not fitting hyperparameters

## [0.6.0] - 2018-08-09
### Added
* Changed ProbitGPR to use numerical solution, drastic speed boost
  * Now uses SKLearn's kernels
### Changed
* TensorFlow implementation of ProbitGPR moved to separate file `tf_probit_gpr.py`
  * Didn't want to delete the TF implementation, it may prove useful later
  * Moved `kernels.py` -> `tf_kernels.py`
  * Moved `newton_raphson.py` -> `tf_newton_raphson.py`

## [0.5.0] - 2018-07-30
### Added
* Added GP-UCB criteria for selection of next points
### Fixed
* Fixed `ret_max` argument to `ABOptimizer.plot()`
### Changed
* Renamed `model.py` --> `ab_optimizer.py`

## [0.4.2] - 2018-06-06
### Changed
* `ABOptimizer.get_optimal_next_N` now returns `X_compare` and `Prefs` (in addition to `X_next`)

## [0.4.1] - 2018-06-05
### Fixed
* Fixed but with `length_scale` argument of `ABOptimizer`

## [0.4] - 2018-06-04
### Added
* `get_optimal_next_N()` - returns the optimal next N points for testing
* Support for 2D plotting
* Tests!
  * Adding tests. Only covers `data_structs` for now

### Changed
* Split the ABOptimizer and ProbitGPR into two separate pieces
* ABData - Can now

## [0.3] - 2018-05-14
### Added
* Hyperparameter optimization
* Newton-Raphson optimizer

## [0.2] - 2018-04-17
### Added
* Class based, parameterized kernels
### Changed
* Using Newton-Raphson recursion to optimize fMAP (was using gradient descent)
* Graph is now defined during initialization
* Misc speed boosts

## [0.1] - 2018-03-23
### Added
* Basic AB optimization with tensorflow backend
