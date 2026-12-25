"""Physics-inspired constraints, plus exact 1D heat solution as verification reference."""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

class PhysicsRegressor:
    """A positive monotone maturity factor times a learned composition strength.
    Not a PDE PINN; this model makes a restrictive age assumption for comparison.
    """
    @staticmethod
    def maturity(age):
        return np.maximum(1e-6,1-np.exp(-np.sqrt(np.maximum(age,0)/14)))
    def fit(self,x,y):
        self.model=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(48,24),activation='tanh',solver='lbfgs',max_iter=500,random_state=42,alpha=.05))
        self.model.fit(x[:,:7],np.log(np.maximum(y,1e-5)/self.maturity(x[:,7])))
        return self
    def predict(self,x):
        return np.exp(np.clip(self.model.predict(x[:,:7]),-8,8))*self.maturity(x[:,7])

def thermal_reference(alpha,length,t,amplitude):
    x=np.linspace(0,length,51)
    u=amplitude*np.sin(np.pi*x/length)*np.exp(-alpha*(np.pi/length)**2*t)
    return dict(x_m=x.tolist(),temperature_rise_c=u.tolist(),max_rise_c=float(u.max()),fourier_number=alpha*t/length**2,
        method='Analytical 1D transient heat conduction, constant diffusivity, zero boundary temperature rise, sinusoidal initial condition',
        limitations='User-supplied illustrative diffusivity, no measured concrete thermal property, hydration, fire rating, or validated structural design.')
