import plotly.express as px
import plotly.graph_objects as go
import os

def visualize(df, output_dir):
    # Scatter Plot with Density Contour
    fig = px.density_contour(df, x="psi_discrete", y="psi_semantic", color="model",
                             title="Density Contour: PSI Discrete vs Semantic",
                             marginal_x="histogram", marginal_y="histogram")

    # Only apply contour settings to the density contour trace(s)
    for trace in fig.data:
        if isinstance(trace, go.Contour):
            trace.update(contours_coloring="fill", contours_showlabels=True)

    fig.write_image(os.path.join(output_dir, "density_contour_plot.png"), scale=3)
    fig.show()

    # Violin Plot for PSI Discrete
    fig1 = px.violin(df, x='model', y='psi_discrete', box=True, points="all",
                     title="Violin Plot: PSI Discrete Variation", color='model')
    fig1.write_image(os.path.join(output_dir, "violin_discrete.png"), scale=3)
    fig1.show()

    # Violin Plot for PSI Semantic
    fig2 = px.violin(df, x='model', y='psi_semantic', box=True, points="all",
                     title="Violin Plot: PSI Semantic Variation", color='model')
    fig2.write_image(os.path.join(output_dir, "violin_semantic.png"), scale=3)
    fig2.show()

    # Bar Plot: Mean PSI Discrete per Model with Error Bars
    discrete_stats = df.groupby("model")["psi_discrete"].agg(["mean", "std"]).reset_index()
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        x=discrete_stats["model"],
        y=discrete_stats["mean"],
        error_y=dict(type='data', array=discrete_stats["std"]),
        name="PSI Discrete",
        marker_color="indianred"
    ))
    fig3.update_layout(title="Mean PSI Discrete with Std. Dev", xaxis_title="Model", yaxis_title="PSI Discrete")
    fig3.write_image(os.path.join(output_dir, "bar_discrete_error.png"), scale=3)
    fig3.show()

    # Bar Plot: Mean PSI Semantic per Model with Error Bars
    semantic_stats = df.groupby("model")["psi_semantic"].agg(["mean", "std"]).reset_index()
    fig4 = go.Figure()
    fig4.add_trace(go.Bar(
        x=semantic_stats["model"],
        y=semantic_stats["mean"],
        error_y=dict(type='data', array=semantic_stats["std"]),
        name="PSI Semantic",
        marker_color="steelblue"
    ))
    fig4.update_layout(title="Mean PSI Semantic with Std. Dev", xaxis_title="Model", yaxis_title="PSI Semantic")
    fig4.write_image(os.path.join(output_dir, "bar_semantic_error.png"), scale=3)
    fig4.show()