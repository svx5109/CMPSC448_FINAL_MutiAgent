import os
import time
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
    \n\nUsing this information, suggest an itinerary for the user's trip.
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

# Main loop
def main():
    select_system()
    prompt = get_user_inputs()

    print()

    if not is_multi_agent:
        print(Travel_Agents.travel_planner_solo.run(prompt))
    else:
        print(Travel_Agents.travel_planner_multi.run(prompt))

main()

