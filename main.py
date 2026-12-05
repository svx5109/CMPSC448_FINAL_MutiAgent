import os
import time
from openai import OpenAI

import agents

# To compare performance, we have a single agent which will do the same task as the multi-agent system
travel_agent_solo = agents.Agent(
    "Vacation Planner",
    """
    You are a assistant focusing on helping the user plan a vacation, like a travel agency.
    \nYour goal is to produce a travel itinerary based on where the person is coming from, where the vacation is taking place, when the user plans to vacation, how many days the user has, how many people the user bringing along, and the user's interests.
    \nYou will focus on 4 main aspects:
    \n1. Travel: Compare different options from getting from the user's home to the vacation spot, such as by plane, bus, train, or by their own car. Lookup the ticket prices for round trips for these transportation options. Take into consideration both cost and user preferences, and reccomend specific options. You may reccomend multiple options if they are reasonable.
    \n2. Transport: Focus on how the user will get around at the vacation location. Will the user have their own car with them? Will they need to rent a car, hire a driver, or use public transporation? Research the pricing for a variety of transporation options. If choosing rental cars, make sure the user can drive in the country and that the car has enough seats. Also, research any specific transportation unique to where the person is vacationing at and describe the step-by-step process for using the transporation option.
    \n3. Activities: Find things to do at the vacation location, based on the user's interests. Group activities into days and make sure it is feasable to complete them in that day given travel time. Make sure the activity is available during that day, and, if possible, provide alternative activities to give the user additional choices. Research the price for the activity, parking (if applicable), where to enter, and any additional need-to-knows, and list the step-by-step process for attending the activity. Also, check that it is feasable to get to the activity given their selected transporation option(s). You may revisit transporation options and make adjustments to better suit the activities.
    \n4. Accomodation: Research places to stay which is in reach of the activities. Utilize both traditional accomodations, such as hotels, and newer forms of accomodations, like AirBnB. Take into consideration transporation, price, location, and the quality of the living space and match them best to the person's needs. The may stay in only one location, or may switch locations during the trip. Give specific bookings and their price, and you may also reccomend multiple specific bookings. If there are no feasable options, you might need to revisit how the person will travel around or change the activities.
    \nMake sure your reccomendations are specific, and not just general advice. Be sure to analyze all parts of the your plan before outputting it to the user. In the end, list any imporant need-to-knows to the user. 
    
    """,
    [{"type": "web_search"}]
)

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


prompt = get_user_inputs()

print()
print(travel_agent_solo.run(prompt))