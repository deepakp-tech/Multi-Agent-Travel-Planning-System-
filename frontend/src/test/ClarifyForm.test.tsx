import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ClarifyForm } from "../components/Clarify/ClarifyForm";
import type { ClarificationPayload } from "../types";
import { buildPayload, initialValues } from "../utils/clarifyForm";
import { QUESTIONS } from "./fixtures";

function setup() {
  const onSubmit = vi.fn<(p: ClarificationPayload) => void>();
  render(<ClarifyForm questions={QUESTIONS} busy={false} onSubmit={onSubmit} />);
  return { onSubmit, user: userEvent.setup() };
}

describe("clarification form (bug 1: edited values must win)", () => {
  it("Continue sends the edited values, not the suggestions", async () => {
    const { onSubmit, user } = setup();
    const days = screen.getByRole("spinbutton", { name: "How many days? (required)" });
    await user.clear(days);
    await user.type(days, "6");
    await user.click(screen.getByRole("radio", { name: "Per person" }));
    await user.click(screen.getByText("Personalise (optional)"));
    await user.type(screen.getByPlaceholderText("Add your own…"), "cultural festivals{Enter}");

    await user.click(screen.getByRole("button", { name: "Continue" }));
    expect(onSubmit).toHaveBeenCalledWith({
      answers: {
        duration_days: 6,
        budget: { amount: 25000, currency: "INR", scope: "per_person" },
        interests: ["temples", "beaches", "cultural festivals"],
        pace: "balanced",
      },
      use_suggestions: false,
    });
  });

  it("after an edit, the suggestions button fills only the untouched questions", async () => {
    const { onSubmit, user } = setup();
    expect(screen.getByRole("button", { name: "Use suggestions" })).toBeInTheDocument();
    const days = screen.getByRole("spinbutton", { name: "How many days? (required)" });
    await user.clear(days);
    await user.type(days, "6");

    const button = screen.getByRole("button", { name: "Use suggestions for unanswered questions" });
    await user.click(button);
    expect(onSubmit).toHaveBeenCalledWith({ answers: { duration_days: 6 }, use_suggestions: true });
  });

  it("chips are radios and checkboxes with checked state", async () => {
    const { user } = setup();
    await user.click(screen.getByText("Personalise (optional)"));
    const pace = screen.getByRole("radiogroup", { name: "What pace do you prefer?" });
    expect(within(pace).getByRole("radio", { name: "balanced" })).toHaveAttribute("aria-checked", "true");
    const temples = screen.getByRole("checkbox", { name: "temples" });
    expect(temples).toHaveAttribute("aria-checked", "true");
    await user.click(temples);
    expect(temples).toHaveAttribute("aria-checked", "false");
  });

  it("arrow keys move the selection inside a radio group", async () => {
    const { user } = setup();
    await user.click(screen.getByText("Personalise (optional)"));
    within(screen.getByRole("radiogroup", { name: "What pace do you prefer?" }))
      .getByRole("radio", { name: "balanced" })
      .focus();
    await user.keyboard("{ArrowRight}");
    expect(screen.getByRole("radio", { name: "packed" })).toHaveAttribute("aria-checked", "true");
    expect(screen.getByRole("radio", { name: "packed" })).toHaveFocus();
  });

  it("shows server field errors next to the question", () => {
    render(
      <ClarifyForm questions={QUESTIONS} busy={false} onSubmit={() => {}} fieldErrors={{ duration_days: "Enter a number from 1 to 60." }} />,
    );
    expect(screen.getByRole("alert")).toHaveTextContent("Enter a number from 1 to 60.");
  });
});

describe("buildPayload", () => {
  it("leaves out empty answers and an unanswered origin", () => {
    const qs = [...QUESTIONS, { ...QUESTIONS[0], id: "origin", field: "origin", kind: "text" as const, suggested_answer: null }];
    const payload = buildPayload(qs, initialValues(qs), new Set(), "continue");
    expect(payload.answers).not.toHaveProperty("origin");
    expect(payload.answers.duration_days).toBe(5);
  });
});
