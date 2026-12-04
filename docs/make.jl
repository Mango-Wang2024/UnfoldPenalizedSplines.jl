using Documenter

makedocs(;
    root=@__DIR__,
    sitename="UnfoldPenalizedSplines.jl",
    format=Documenter.HTML(; inventory_version="1.0.0"),
    pages=[
        "Home" => "index.md",
        "Tutorials" => ["Penalized non-linear splines" => "tutorials/erp_effects.md"],
        "Explanations" => ["Smoothing in action" => "explanations/smoothing_in_action.md"],
    ],
)
