import os
import time
import json
from openai import OpenAI

import agents
from agents import Travel_Agents

# global variables
is_multi_agent = None

# checks if text is a integer
def is_int(text: str):
    try:
        int(text)
        return True
    except ValueError:
        return False

# gets a user's starting inputs for a vacation
def get_user_inputs():
    start_date = input("\nWhat date do you plan to leave for your vacation?\n")
    return_date = input("\nWhen do you plan to go back?\n")
    start_place = input("\nWhere are you departing from?\n")
    destination = input("\nWhere are you going?\n")
    budget = input("\nWhat is you budget? Include the currency you are using.\n")
    people_coming = input("\nWho is coming with you?\n")
    can_drive = input("\nCan you drive in the location of your vacation?\n")
    interests = input(f"\nWhat types of things interest you at {destination}?\n")
    attractions = input(f"\nWhat existing activities are you interested in doing at {destination}? Write N/A if no answer.\n")
    accomodation = input("\nWhat particular things you look for in accomodation. Do you want any particular type of accomodation (Specific hotel chains, AirBnB)? Write N/A if no answer.\n")
    additional_info = input("\nAny additional info or preferences that need to be considered for this trip? Write N/A if no answer.\n")

    prompt = f"""
    - The user plan to take a vacation to {destination}, leaving on {start_date} and returning on {return_date}. They are departing from {start_place}. Here is some info about the traveler:
    \n- Budget: {budget}
    \n- People coming with them: {people_coming}
    \n- Can drive in the location: {can_drive}
    \n- Interests for {destination}: {interests}
    \n- Attractions that the user interested in: {attractions}
    \n- Accomodation preferences: {accomodation}
    \n- Additional info: {additional_info}
    """
    return prompt

# Let the user select between a single-agent system or a multi-agent system
def select_system():
    global is_multi_agent
    
    print("Which system do you want to use?\n1. Single-Agent (cheaper)\n2. Multi-Agent (better performance)")
    while is_multi_agent == None:
        output_text = input("Select option number: ")
        if is_int(output_text):
            option_number = int(output_text)
            if option_number == 1:
                is_multi_agent = False
            elif option_number == 2:
                is_multi_agent = True
            else:
                print("Not a valid option number!\n")
        else:
            print("Not a number!\n")

# prints the JSON iteneary text
def print_itinerary(output_json: str):
    try:
        itinerary_data = json.loads(output_json)
    except json.JSONDecodeError as e:
        raise ValueError(f"The agent returned invalid JSON: {e}")

    itinerary = itinerary_data.get("itinerary")

    # prints an option
    def print_option(option, heading):
        if not isinstance(option, dict):
            raise ValueError(f"{heading} contains an invalid option.")

        print(f"\n{heading}: {option.get('name', 'Unnamed option')}")

        # prints the option fields
        if option.get("cost_per_person") is not None:
            print(f"Cost per person: {option['cost_per_person']}")
        if option.get("booking_url"):
            print(f"Booking URL: {option['booking_url']}")
        if option.get("address"):
            print(f"Address: {option['address']}")
        if option.get("reasoning"):
            print(f"Reasoning: {option['reasoning']}")

        # prints the usage steps field
        usage_steps = option.get("usage_steps", [])
        if usage_steps:
            print("Steps:")
            for i in range(len(usage_steps)):
                step = usage_steps[i]
                print(f"  {i}. {step}")

        # prints the available times field
        availability = option.get("availability", [])
        if availability:
            print("Availability:")
            for period in availability:
                dates = period.get("dates", [])
                opening_time = period.get("opening_time", "")
                closing_time = period.get("closing_time", "")
                print(f"  Dates: {', '.join(dates)}")
                if opening_time or closing_time:
                    print(f"  Hours: {opening_time} - {closing_time}")

        # prints the need-to-know field
        if option.get("need_to_know"):
            print(f"Need to know: {option['need_to_know']}")

    print("\n" + "=" * 72)
    print("VACATION ITINERARY")
    print("=" * 72)

    # prints fields
    print(f"Dates: {itinerary_data.get('start_date', 'N/A')} to "
          f"{itinerary_data.get('end_date', 'N/A')}")
    print(f"Origin: {itinerary_data.get('origin', 'N/A')}")
    print(f"Destination: {itinerary_data.get('destination', 'N/A')}")
    print(f"Travelers: {itinerary_data.get('traveler_count', 'N/A')}")
    print(f"Budget: {itinerary_data.get('budget', 'N/A')}")

    for day in itinerary:
        print("\n" + "-" * 72)
        print(f"DAY: {day.get('date', 'N/A')}")
        print("-" * 72)

        if day.get("description"):
            print(f"\n{day['description']}")

        if day.get("travel_options"):
            for option in day["travel_options"]:
                print_option(option, "TRAVEL")

        if day.get("transportation_options"):
            for option in day["transportation_options"]:
                print_option(option, "TRANSPORTATION")

        if day.get("activity_options"):
            for option in day["activity_options"]:
                print_option(option, "ACTIVITIES")

        if day.get("accommodation_options"):
            for option in day["accommodation_options"]:
                print_option(option, "ACCOMMODATION")

    if itinerary_data.get("additional_information"):
        print("\n" + "-" * 72)
        print("ADDITIONAL INFORMATION")
        print("-" * 72)
        print(itinerary_data["additional_information"])

# Main loop
def main():
    select_system()
    prompt = get_user_inputs()

    print()

    if is_multi_agent:
        output_json = Travel_Agents.travel_planner_multi.run(prompt)
    else:
        output_json = Travel_Agents.travel_planner_solo.run(prompt)

    print_itinerary(output_json)

    print("\nRaw JSON:")
    print(output_json)

main()

