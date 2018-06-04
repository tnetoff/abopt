# TODO
* Optimizer
  * Implement 2nd order optimization method
* Hyperparameters
  * Implement basic hyperparameter learning
  * Implement concurrent hyperparameter learning (Learn both f and theta at the same time)
* Test the efficiency of using tf.erf vs tf.dist.norm
    
# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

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
