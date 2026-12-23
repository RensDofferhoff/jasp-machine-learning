//
// Copyright (C) 2013-2021 University of Amsterdam
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as
// published by the Free Software Foundation, either version 3 of the
// License, or (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public
// License along with this program.  If not, see
// <http://www.gnu.org/licenses/>.
//

import QtQuick
import QtQuick.Layouts
import JASP.Controls

import "./common/ui" as UI
import "./common/tables" as TAB

Form
{
	info: qsTr("The prediction analysis applies a trained machine learning model (saved to the workspace from any supervised Machine Learning analysis) to a new dataset. Bind the new observations to 'New data' and the saved model dataset to 'Trained model'.")

	VariablesForm
	{
		datasetSlot:							"data"

		AvailableVariablesList
		{
			name:								"variables"
		}

		AssignedVariablesList
		{
			id:									predictors
			name:								"predictors"
			title:								qsTr("Features")
			allowedColumns:						["scale", "nominal"]
			allowAnalysisOwnComputedColumns:	false
		}
	}

	Group
	{
		title:									qsTr("Tables")

		CheckBox
		{
			id:									predictionsTable
			name:								"predictionsTable"
			label:								qsTr("Predictions for new data")
			checked:							true

			Row
			{
				spacing:						5 * preferencesModel.uiScale
				enabled:						predictionsTable.checked

				IntegerField
				{
					name:						"fromIndex"
					text:						qsTr("Cases")
					defaultValue:				1
					min:						1
					max:						999999
				}

				IntegerField
				{
					name:						"toIndex"
					text:						qsTr("to")
					defaultValue:				20
					max:						999999
					min:						1
				}
			}

			CheckBox
			{
				name:							"predictionsTableFeatures"
				label:							qsTr("Add features")
			}
		}

		CheckBox
		{
			text:								qsTr("Explain predictions")
			name:								"tableShap"
		}
	}

	UI.ExportResults {
		enabled:								predictors.count > 0
		showSave:								false
		showProbs:								true
	}
}
