from dataclasses import dataclass, field


@dataclass
class Food:
    """Represents an ordered food or drink item."""

    name: str
    price: float
    quantity: int
    modifier: str | None = None

    @property
    def line_total(self) -> float:
        return self.price * self.quantity


class FoodMgr:
    """Tracks ordered items and prints summaries or receipts."""

    def __init__(self, tax_rate: float = 0.08):
        self.food_list: list[Food] = []
        self.tax_rate = tax_rate

    def add_food(self, item: Food) -> None:
        for current in self.food_list:
            if current.name == item.name and current.modifier == item.modifier:
                current.quantity += item.quantity
                return
        self.food_list.append(item)

    def remove_food(self, foodname: str, modifier: str | None = None) -> bool:
        for idx, current in enumerate(self.food_list):
            if current.name == foodname and (modifier is None or current.modifier == modifier):
                del self.food_list[idx]
                return True
        return False

    def change_quantity(
        self,
        foodname: str,
        new_quantity: int,
        modifier: str | None = None,
    ) -> bool:
        if new_quantity <= 0:
            return self.remove_food(foodname, modifier=modifier)

        for current in self.food_list:
            if current.name == foodname and (modifier is None or current.modifier == modifier):
                current.quantity = new_quantity
                return True
        return False

    def get_food_list(self) -> list[Food]:
        return self.food_list

    def print_item(self) -> float:
        subtotal = 0.0
        for current in self.food_list:
            line_cost = current.line_total
            mod_text = f" ({current.modifier})" if current.modifier else ""
            print(f"{current.name}{mod_text} x{current.quantity} - ${line_cost:.2f}")
            subtotal += line_cost
        return subtotal

    def print_receipt(self) -> None:
        print("Receipt")
        subtotal = self.print_item()
        tax_amount = subtotal * self.tax_rate
        total = subtotal + tax_amount
        print(f"Subtotal: ${subtotal:.2f}")
        print(f"Tax ({self.tax_rate * 100:.0f}%): ${tax_amount:.2f}")
        print(f"Total: ${total:.2f}\n")

    def summary(self) -> None:
        print("Here is a reminder of what you have:")
        subtotal = self.print_item()
        print(f"Current Subtotal: ${subtotal:.2f}\n")

    def reset(self) -> None:
        self.food_list = []
