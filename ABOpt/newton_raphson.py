from tensorflow.python.ops import math_ops
from tensorflow.python.ops import gradients
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import linalg_ops
from tensorflow.python.ops import tensor_array_ops
from tensorflow.python.ops import control_flow_ops
from tensorflow.python.util import nest
from tensorflow.python.eager import context
from tensorflow.python.training import optimizer
from tensorflow.python.training import training_ops
from tensorflow.python.framework import ops
from tensorflow.python.framework import dtypes

class NewtonRaphsonOptimizer(optimizer.Optimizer):
    # Values for gate_Gradients
    GATE_NONE = 0
    GATE_OP = 1
    GATE_GRAPH = 2
    
    def __init__(self, learning_rate=1.0,  use_locking=False, name="NewtonRaphson"):
        super(NewtonRaphsonOptimizer, self).__init__(use_locking, name)
        self._learning_rate = learning_rate
        self._learning_rate_tensor = None

    def compute_gradients(self,
                          loss,
                          var_list=None,
                          gate_gradients=GATE_OP,
                          aggregation_method=None,
                          colocate_gradients_with_ops=False,
                          grad_loss=None):
        '''
        Compute Newton-Raphson gradients (H*g).
        '''

        # If var_list is None, get all trainable variables. Else, flatten list
        if var_list is None:
            var_list = (
                variables.trainable_variables() +
                ops.get_collection(ops.GraphKeys.TRAINABLE_RESOURCE_VARIABLES))
        else:
            var_list = nest.flatten(var_list)
        
        # Get gradients and variables, from which we compute hessians
        grads_and_vars = super(NewtonRaphsonOptimizer, self).compute_gradients(loss,
                                                                               var_list,
                                                                               gate_gradients,
                                                                               aggregation_method,
                                                                               colocate_gradients_with_ops,
                                                                               grad_loss)
        
        # Compute the hessians
        hessians = []
        for gradient, x in (grads_and_vars): #i in range(len(grads_and_vars)):
            # change shape to one-dimension without graph branching    
            gradient = array_ops.reshape(gradient, [-1])
            #x = array_ops.reshape(x, [-1])
            
            # Declare an iterator and tensor array loop variables for the gradients.
            n = array_ops.size(x)
            loop_vars = [
                array_ops.constant(0, dtypes.int32),
                tensor_array_ops.TensorArray(x.dtype, n)
            ]
            # Iterate over all elements of the gradient and compute second order
            # derivatives.
            _, hessian = control_flow_ops.while_loop(
                lambda j, _: j < n,
                lambda j, result: (j + 1,
                              result.write(j, gradients.gradients(gradient[j], x)[0])),
                loop_vars
            )
            
            _shape = array_ops.shape(x)
            _reshaped_hessian = array_ops.reshape(hessian.stack(),
                                                  array_ops.concat((_shape, _shape), 0))
            _reshaped_hessian = array_ops.squeeze(_reshaped_hessian)
            hessians.append(_reshaped_hessian)

        # Multiply hessians and gradients
        grads = []
        for i in range(len(var_list)):
            # Reshape gradients, hessian to be [Nx1], [NxN]
            g = array_ops.reshape(grads_and_vars[i][0], [-1,1])
            H = array_ops.reshape(hessians[i], [g.shape[0], g.shape[0]])

            # Compute (Hinv x g), and reshape to match var
            grad = linalg_ops.matrix_solve_ls(H,g)
            _reshaped_grad = array_ops.reshape(grad, array_ops.shape(var_list[i]))

            # Append
            grads.append(_reshaped_grad)
            
        # Zip and return
        grads_and_vars = list(zip(grads, var_list))
        return grads_and_vars

    def _apply_dense(self, grad, var):
        return training_ops.apply_gradient_descent(
            var,
            math_ops.cast(self._learning_rate_tensor, var.dtype.base_dtype),
            grad,
            use_locking=self._use_locking).op

    def _prepare(self):
        if not context.executing_eagerly() or self._learning_rate_tensor is None:
            self._learning_rate_tensor = ops.convert_to_tensor(self._learning_rate,
                                                               name="learning_rate")
