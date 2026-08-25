import pytest
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PyConv import stats


def test_load_and_group_csv(tmp_path):
    f1 = tmp_path / "Lorg_sim1_RCE_100_000.csv"
    f2 = tmp_path / "UP_sim1_RCE_100_000.csv"
    
    df1 = pd.DataFrame([["Lorg", 0.5, 0.6]])
    df2 = pd.DataFrame([["nUP", 10, 12]])
    
    df1.to_csv(f1, index=False, header=False)
    df2.to_csv(f2, index=False, header=False)
    
    csv_dict = stats._load_sim_csv(
        directory=str(tmp_path),
        csv_keywords=["Lorg_", "UP_"],
    )
    assert len(csv_dict) == 2
    
    grouped = stats._group_sim_csv(csv_dict, csv_keywords=["Lorg_", "UP_"])
    assert len(grouped) == 1


def test_stats_plot_r():
    grouped = {
        "sim1": {
            "time": [0, 1, 2],
            "Lorg": [0.5, 0.6, 0.7],
        }
    }
    fig, ax = stats._stats_plot_R(
        csvdata=grouped,
        x1_var="time",
        y_var="Lorg",
        xlabel="Time",
        ylabel="Lorg",
        title="Test Plot",
        cmap="Blues",
    )
    assert fig is not None
    assert ax is not None
    plt.close(fig)

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
