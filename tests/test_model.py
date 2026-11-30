import numpy as np
import pytest
from ng.model import Room, Hybrid, DEFAULT_GENOME
from ng.baselines import make_agent

def test_room_heat_and_delay():
    r=Room(1,dict(mapping=[1,0,2,3],ambient=44.,inertia=.5,cooling=2,delay=1))
    assert r.step(2)[0][0]==44
    x,reward=r.step(0)
    assert x[0]==43 and reward==39 and r.energy==1.2
    assert r.step(0)[0][0]<43

def test_no_passive_target():
    r=Room(1)
    for _ in range(100): r.step(0)
    assert r.temp>31

@pytest.mark.parametrize('name',['random','oracle','tabular','ann','stdp','lookup','evolved'])
def test_agent_resume(name):
    r=Room(22)
    ag=make_agent(name,DEFAULT_GENOME,9,mapping=r.mapping)
    for _ in range(10):
        x=r.obs.copy(); a=ag.choose(x); y,v=r.step(a); ag.observe(x,a,y,v)
    other=make_agent(name,DEFAULT_GENOME,91,mapping=r.mapping)
    other.restore(ag.state())
    for _ in range(10):
        x=r.obs.copy(); a=ag.choose(x); assert a==other.choose(x)
        y,v=r.step(a)
        for z in (ag,other): z.observe(x,a,y,v)
    for k,v in ag.state().items(): np.testing.assert_array_equal(v,other.state()[k])
