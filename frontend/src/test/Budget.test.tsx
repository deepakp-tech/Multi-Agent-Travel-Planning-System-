import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { BudgetBadge } from "../components/common/Badges";
import { BudgetBar } from "../components/Results/BudgetView";
import { BudgetStamp } from "../components/TripCard/BudgetStamp";
import { BUDGET_OVER } from "./fixtures";

const WITHIN = { ...BUDGET_OVER, limit: 50000, fits: true, over_by: null };
const UNCHECKED = { ...BUDGET_OVER, limit: null, fits: null, over_by: null };

describe("budget badge", () => {
  it("says by how much the plan is over budget", () => {
    render(<BudgetBadge budget={BUDGET_OVER} />);
    expect(screen.getByRole("status")).toHaveTextContent("Over budget by ₹2,688");
    expect(screen.getByRole("status")).toHaveTextContent("₹39,688 estimated vs ₹37,000 budget");
  });

  it("shows within budget and unchecked states", () => {
    const { rerender } = render(<BudgetBadge budget={WITHIN} />);
    expect(screen.getByRole("status")).toHaveTextContent("Within budget₹39,688 of ₹50,000");
    rerender(<BudgetBadge budget={UNCHECKED} />);
    expect(screen.getByRole("status")).toHaveTextContent("no budget given");
  });

  it("the passport stamp shows the overage", () => {
    render(<BudgetStamp budget={BUDGET_OVER} />);
    expect(screen.getByRole("status")).toHaveTextContent("Over budgetby ₹2,688");
  });

  it("the bar describes total, budget and overage for screen readers", () => {
    render(<BudgetBar budget={BUDGET_OVER} />);
    expect(screen.getByRole("img")).toHaveAccessibleName(
      "Estimated total ₹39,688 against a budget of ₹37,000, over by ₹2,688. transport ₹27,688, stay ₹12,000",
    );
    expect(screen.getByText("over budget")).toBeInTheDocument();
  });
});
