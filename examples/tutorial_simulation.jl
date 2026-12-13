# The tutorial simulation (pink noise) and its true effects, shared by the scripts and notebooks
# in this folder. Same seed as the tutorial, so every run gives the same data.
design = UnfoldSim.RepeatDesign(UnfoldSim.SingleSubjectDesign(; conditions=Dict(
    :condition => ["car", "face"], :continuous => collect(range(-5, 5; length=40))),
    event_order_function=UnfoldSim.shuffle), 25)
p1 = (p100(; sfreq=100), @formula(0 ~ 1), [5], Dict(), 0)
n1 = (n170(; sfreq=100), @formula(0 ~ 1 + condition), [5, 3], Dict(), 0)
p3 = (p300(; sfreq=100), @formula(0 ~ 1 + continuous + continuous^2), [5, 1, 0.2], Dict(), 0)
data, evts = UnfoldSim.predef_eeg(UnfoldSim.MersenneTwister(1), design, UnfoldSim.LinearModelComponent, [p1, n1, p3]; noiselevel=8)
evts.x1 = evts.continuous
evts.x2 = rand(UnfoldSim.MersenneTwister(1), size(evts, 1))
shape(b, t) = t < 0 || round(Int, 100t) + 1 > length(b) ? 0.0 : b[round(Int, 100t) + 1]
times = range(-0.1, 0.5; step=0.01)
p300_window = extrema(filter(t -> shape(p3[1], t) > 0.05maximum(p3[1]), times))
x1_grid = collect(range(-2, 2; length=21))
true_effect(t, x) = 5shape(p1[1], t) + 6.5shape(n1[1], t) + (5 + x + 0.2x^2) * shape(p3[1], t)
