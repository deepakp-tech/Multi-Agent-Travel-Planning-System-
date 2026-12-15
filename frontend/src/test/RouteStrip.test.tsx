import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { LegTicket, RouteStrip } from "../components/Results/RouteStrip";
import { PLAN } from "./fixtures";

describe("route strip from ItineraryPlan", () => {
  it("shows the start city then each stop with its nights", () => {
    render(<RouteStrip plan={PLAN} onJump={() => {}} />);
    const pins = within(screen.getByRole("list", { name: "Route" })).getAllByRole("listitem");
    expect(pins.map((p) => p.textContent)).toEqual([
      "BengaluruStart",
      "Puri3 nights · day 1, go to day 1",
      "Konark2 nights · day 4, go to day 4",
    ]);
  });

  it("clicking a stop jumps to its arrival day", async () => {
    const onJump = vi.fn();
    render(<RouteStrip plan={PLAN} onJump={onJump} />);
    await userEvent.click(screen.getByRole("button", { name: /Konark/ }));
    expect(onJump).toHaveBeenCalledWith(4);
  });

  it("a leg ticket shows mode, route, duration, cost basis and source", async () => {
    const onSource = vi.fn();
    render(
      <ul>
        <LegTicket leg={PLAN.legs[0]} currency="INR" onSource={onSource} />
        <LegTicket leg={PLAN.legs[1]} currency="INR" onSource={onSource} />
      </ul>,
    );
    const [flight, car] = screen.getAllByRole("listitem");
    expect(flight).toHaveTextContent("flight");
    expect(flight).toHaveTextContent("Bengaluru → to Puri");
    expect(flight).toHaveTextContent("2h 20m");
    expect(flight).toHaveTextContent("₹27,688 (from tool)");
    expect(car).toHaveTextContent("₹1,500 (estimate)");
    expect(within(car).queryByRole("button", { name: /Source/ })).toBeNull();
    await userEvent.click(within(flight).getByRole("button", { name: "Source 1" }));
    expect(onSource).toHaveBeenCalledWith(1);
  });
});
